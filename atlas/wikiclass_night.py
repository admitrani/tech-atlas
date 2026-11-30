"""Two experiments on the pilot (atlas/wikiclass.py), run unattended:

1. links: for every pilot article, how many of its links point to a reference set of technology articles (the
   entries of the 290 expert lists kept in data/catalog.db and the articles of the old catalogue). Tech articles
   link to tech articles; the share is a hint the text alone does not give.
2. bert: a small language model (microsoft/deberta-v3-small) fine-tuned on our labels, instead of word counts.

Then every variant is measured on the hidden random tests (test + test2) and a report is written.

    python -m atlas.wikiclass_night links | bert | report | all
"""
from __future__ import annotations

import math
import re
import sqlite3
import sys
import time
from urllib.parse import unquote

import numpy as np

from . import config
from .catalog import zim
from .wikiclass import DB, EMB, connect

REPORT = config.ROOT / "logs" / "wikiclass_night_report.txt"


def _cols(con):
    return [r[1] for r in con.execute("PRAGMA table_info(art)")]


def reference_titles() -> set[str]:
    ref = set()
    cat = sqlite3.connect(config.DATA / "catalog.db")
    ref |= {r[0] for r in cat.execute("SELECT DISTINCT article FROM entries WHERE article IS NOT NULL "
                                      "AND list IN (SELECT title FROM lists WHERE keep=1)")}
    old = sqlite3.connect(config.DATA / "atlas.db")
    ref |= {r[0] for r in old.execute("SELECT enwiki FROM concepts WHERE status='accepted' AND enwiki IS NOT NULL")}
    return ref


def links():
    con = connect()
    for c in ("n_links", "n_ref"):
        if c not in _cols(con):
            con.execute(f"ALTER TABLE art ADD COLUMN {c} INTEGER")
    ref = reference_titles()
    a = zim()
    cache: dict[str, str | None] = {}

    def resolve(path):
        if path in cache:
            return cache[path]
        t = None
        if a.has_entry_by_path(path):
            e, h = a.get_entry_by_path(path), 0
            while e.is_redirect and h < 5:
                e, h = e.get_redirect_entry(), h + 1
            t = e.title
        if len(cache) < 3_000_000:
            cache[path] = t
        return t

    rows = con.execute("SELECT id, title FROM art WHERE n_links IS NULL").fetchall()
    t0 = time.time()
    out = []
    for k, (cid, title) in enumerate(rows, 1):
        n = r = 0
        p = title.replace(" ", "_")
        if a.has_entry_by_path(p):
            e = a.get_entry_by_path(p)
            while e.is_redirect:
                e = e.get_redirect_entry()
            html = bytes(e.get_item().content).decode("utf-8", "replace")
            html = html.split('class="zim-footer"')[0]
            seen = set()
            for href in re.findall(r'<a [^>]*href="([^"#?:]+)"', html):
                path = unquote(href).lstrip("./")
                if not path or path in seen or path.startswith("http"):
                    continue
                seen.add(path)
                t = resolve(path)
                if t and t != title:
                    n += 1
                    r += t in ref
        out.append((n, r, cid))
        if k % 2000 == 0:
            con.executemany("UPDATE art SET n_links=?, n_ref=? WHERE id=?", out)
            con.commit()
            out = []
            print(f"  links {k}/{len(rows)} · {time.time() - t0:.0f}s", flush=True)
    con.executemany("UPDATE art SET n_links=?, n_ref=? WHERE id=?", out)
    con.commit()
    print(f"links done in {time.time() - t0:.0f}s")


def _text(title, lead):
    return f"{title}. {lead[:600]}"


def bert(epochs=4, max_len=160, batch=16, lr=3e-5, v2=False):
    """v2: train on the policy-v2 decisions (si vs menor/no, duda left out), write p_bert2, also score the
    reserved final sample, and save the model to data/wikiclass_bert2."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    con = connect()
    col, out_dir = ("p_bert2", "wikiclass_bert2") if v2 else ("p_bert", "wikiclass_bert")
    if col not in _cols(con):
        con.execute(f"ALTER TABLE art ADD COLUMN {col} REAL")
    if v2:
        # every labelled article except the two held-out evaluation samples (eval3, final)
        tr = con.execute("SELECT title, lead, dec='si' FROM art WHERE split IN ('train','train2','test','test2','train3') "
                         "AND dec IN ('si','menor','no')").fetchall()
        te = con.execute("SELECT id, title, lead FROM art WHERE split IN ('eval3','final')").fetchall()
    else:
        tr = con.execute("SELECT title, lead, label FROM art WHERE split IN ('train','train2') AND label IS NOT NULL").fetchall()
        te = con.execute("SELECT id, title, lead FROM art WHERE split IN ('test','test2') AND label IS NOT NULL").fetchall()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    name = "microsoft/deberta-v3-small"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, dtype=torch.float32).float().to(dev)
    y = torch.tensor([r[2] for r in tr])
    w = torch.tensor([1.0, (len(y) - y.sum().item()) / max(1, y.sum().item())], device=dev)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(tr) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    rng = np.random.default_rng(7)
    t0, step = time.time(), 0
    model.train()
    for ep in range(epochs):
        order = rng.permutation(len(tr))
        tot = 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            enc = tok([_text(tr[j][0], tr[j][1]) for j in idx], truncation=True, max_length=max_len,
                      padding="max_length", return_tensors="pt").to(dev)
            out = model(**enc)
            loss = lossf(out.logits, y[idx].to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item(); step += 1
            if step % 50 == 0 and dev.type == "mps":
                torch.mps.empty_cache()
        print(f"  epoch {ep + 1}/{epochs} loss {tot / math.ceil(len(tr) / batch):.3f} · {time.time() - t0:.0f}s", flush=True)
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(te), 64):
            chunk = te[i:i + 64]
            enc = tok([_text(t, l) for _, t, l in chunk], truncation=True, max_length=max_len,
                      padding="max_length", return_tensors="pt").to(dev)
            p = torch.softmax(model(**enc).logits, -1)[:, 1].float().cpu().numpy()
            probs += [(float(v), cid) for v, (cid, _, _) in zip(p, chunk)]
    con.executemany(f"UPDATE art SET {col}=? WHERE id=?", probs)
    con.commit()
    model.save_pretrained(config.DATA / out_dir)
    tok.save_pretrained(config.DATA / out_dir)
    print(f"bert done in {time.time() - t0:.0f}s")


def report():
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    con = connect()
    cols = _cols(con)
    has_links, has_bert = "n_links" in cols, "p_bert" in cols
    q = ("SELECT id, title, lead, source, split, label, COALESCE(wd,''), "
         + ("COALESCE(n_links,0), COALESCE(n_ref,0)" if has_links else "0, 0")
         + (", p_bert" if has_bert else ", NULL") + " FROM art WHERE label IS NOT NULL")
    rows = con.execute(q).fetchall()
    tr = [r for r in rows if r[4] in ("train", "train2")]
    te = [r for r in rows if r[4] in ("test", "test2")]
    emb = np.load(EMB).astype(np.float32)
    ytr, yte = np.array([r[5] for r in tr]), np.array([r[5] for r in te])
    tf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=200_000)
    T1, T2 = tf.fit_transform([f"{r[1]} {r[2]}" for r in tr]), tf.transform([f"{r[1]} {r[2]}" for r in te])
    E1, E2 = csr_matrix(emb[[r[0] for r in tr]]), csr_matrix(emb[[r[0] for r in te]])
    cv = CountVectorizer(binary=True, token_pattern=r"P\d+_Q\d+", lowercase=False, min_df=2)
    W1, W2 = cv.fit_transform([r[6] for r in tr]), cv.transform([r[6] for r in te])

    def linkf(rs):
        return csr_matrix(np.array([[math.log1p(r[7]), math.log1p(r[8]), r[8] / max(1, r[7])] for r in rs]) * 3)

    variants = {"texto+huella+tipo": (hstack([T1, E1, W1]), hstack([T2, E2, W2]))}
    if has_links:
        variants["texto+huella+tipo+enlaces"] = (hstack([T1, E1, W1, linkf(tr)]), hstack([T2, E2, W2, linkf(te)]))
    probs = {}
    for name, (A, B) in variants.items():
        m = LogisticRegression(C=2, max_iter=4000, class_weight="balanced").fit(A.tocsr(), ytr)
        probs[name] = m.predict_proba(B.tocsr())[:, 1]
    if has_bert and all(r[9] is not None for r in te):
        probs["modelo pequeño (deberta)"] = np.array([r[9] for r in te])
        best = "texto+huella+tipo+enlaces" if has_links else "texto+huella+tipo"
        probs["deberta + " + best] = (probs["modelo pequeño (deberta)"] + probs[best]) / 2
    rand = np.array([r[3] == "random" for r in te])
    y = yte[rand]
    lines = [f"Prueba: {rand.sum()} artículos de Wikipedia al azar escondidos ({y.sum()} de tecnología o dudosos)", ""]
    for name, p in probs.items():
        p = p[rand]
        lines.append(f"== {name}")
        for lo in (0.1, 0.15, 0.2):
            for hi in (0.8, 0.9):
                keep, sure = p >= lo, p >= hi
                lines.append(f"  descarta <{lo:.2f}: pierde {((~keep) & (y == 1)).sum() / y.sum():5.1%} de la tecnología · "
                             f"acepta >={hi:.2f}: {sure.mean():5.1%} de Wikipedia, {((sure & (y == 1)).sum() / max(1, sure.sum())):5.1%} acertados · "
                             f"dudosa: {(keep & ~sure).mean():5.1%} de Wikipedia (~{(keep & ~sure).mean() * 7_000_000 / 1000:.0f} mil)")
        lines.append("")
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("links", "all"):
        links()
    if cmd in ("bert", "all"):
        bert()
    if cmd == "bert2":
        bert(v2=True)
    if cmd in ("report", "all"):
        report()


# ------------------------------------------------------------------ policy v2 (two families)
def _v2_probs(splits_eval, extra=None):
    """Fast model (words + meaning fingerprint + Wikidata types + links + number of Wikipedias) trained on the
    policy-v2 decisions; returns (rows, p_linear, p_bert2 or None) for the given evaluation splits. `extra`: name
    of a column with how many core articles link to each article, added as one more signal."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    con = connect()
    has_b = "p_bert2" in _cols(con)
    q = ("SELECT id, title, lead, source, split, dec, fam, COALESCE(wd,''), COALESCE(n_links,0), COALESCE(n_ref,0), "
         "COALESCE(n_sl,0), " + ("p_bert2" if has_b else "NULL") + f", COALESCE({extra or 0},0) FROM art WHERE ")
    tr = con.execute(q + "split IN ('train','train2') AND dec IN ('si','menor','no')").fetchall()
    te = con.execute(q + f"split IN ({','.join('?' * len(splits_eval))})", splits_eval).fetchall()
    emb = np.load(EMB).astype(np.float32)
    tf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=200_000)
    cv = CountVectorizer(binary=True, token_pattern=r"P\d+_Q\d+", lowercase=False, min_df=2)

    def X(rs, fit):
        txt = [f"{r[1]} {r[2]}" for r in rs]
        num = np.array([[math.log1p(r[8]), math.log1p(r[9]), r[9] / max(1, r[8]), math.log1p(r[10]), math.log1p(r[12])]
                        for r in rs]) * 3
        return hstack([tf.fit_transform(txt) if fit else tf.transform(txt), csr_matrix(emb[[r[0] for r in rs]]),
                       cv.fit_transform([r[7] for r in rs]) if fit else cv.transform([r[7] for r in rs]),
                       csr_matrix(num)]).tocsr()

    m = LogisticRegression(C=2, max_iter=4000, class_weight="balanced").fit(X(tr, True), [r[5] == "si" for r in tr])
    pl = m.predict_proba(X(te, False))[:, 1]
    pb = np.array([r[11] for r in te], dtype=float) if has_b and all(r[11] is not None for r in te) else None
    return te, pl, pb


def report2(splits=("test", "test2"), random_only=True, out=None):
    te, pl, pb = _v2_probs(list(splits))
    keep = [i for i, r in enumerate(te) if (r[3] == "random" or not random_only)]
    te, pl = [te[i] for i in keep], pl[keep]
    variants = {"modelo rápido": pl}
    if pb is not None:
        pb = pb[keep]
        variants["modelo pequeño"] = pb
        variants["los dos juntos"] = (pl + pb) / 2
    dec = np.array([r[5] for r in te]); fam = np.array([r[6] or "" for r in te])
    n, si = len(te), dec == "si"
    con_si, ent_si = si & (fam == "concepto"), si & (fam == "entidad")
    lines = [f"Prueba: {n} artículos al azar · {con_si.sum()} conceptos sí · {ent_si.sum()} entidades sí · "
             f"{(dec == 'menor').sum()} entidades menores · {(dec == 'duda').sum()} dudas", ""]
    for name, p in variants.items():
        lines.append(f"== {name}")
        for lo in (0.05, 0.1, 0.2):
            for hi in (0.5, 0.7, 0.9):
                acc, out_ = p >= hi, p < lo
                mid = ~acc & ~out_
                judged = acc & (dec != "duda") & (dec != "fuera")
                lines.append(
                    f"  <{lo:.2f} fuera, >={hi:.2f} dentro · pierde conceptos {(out_ & con_si).sum()}/{con_si.sum()}"
                    f" entidades {(out_ & ent_si).sum()}/{ent_si.sum()} · dentro {acc.mean() * 7e3:.0f} mil, "
                    f"{(judged & si).sum()}/{judged.sum()} bien ({(judged & (dec == 'menor')).sum()} menores, "
                    f"{(judged & (dec == 'no')).sum()} ajenos) · reserva {mid.mean() * 7e3:.0f} mil "
                    f"(conceptos sí en reserva {(mid & con_si).sum()})")
        lines.append("")
    text = "\n".join(lines)
    if out:
        (config.ROOT / "logs" / out).write_text(text)
    print(text)
    return te, variants


def compare_cores(out="wikiclass_cores_report.txt"):
    """Fast model alone vs fast model + 'linked from the core' signal, for each core, on the hidden random tests
    (test + test2) and on the reserved final sample, at comparable precision."""
    variants = {"modelo solo": None, "+ enlaces núcleo estricto (>=0.9)": "in_90",
                "+ enlaces núcleo intermedio (>=0.7)": "in_70", "+ enlaces núcleo grande (>=0.5)": "in_50",
                "+ enlaces todas las listas": "in_00"}
    lines = []
    for ev, splits in (("prueba (test+test2, al azar)", ["test", "test2"]), ("muestra final reservada", ["final"])):
        lines.append(f"##### {ev}")
        base_prec = None
        for name, col in variants.items():
            te, p, _ = _v2_probs(splits, extra=col)
            keep = [i for i, r in enumerate(te) if r[3] == "random" and r[5] != "fuera"]
            te, p = [te[i] for i in keep], p[keep]
            dec = np.array([r[5] for r in te]); fam = np.array([r[6] or "" for r in te])
            con_si, ent_si = (dec == "si") & (fam == "concepto"), (dec == "si") & (fam == "entidad")
            judged = dec != "duda"
            lines.append(f"== {name}")
            for hi in (0.5, 0.7, 0.9):
                acc = p >= hi
                ok, n = (acc & judged & (dec == "si")).sum(), (acc & judged).sum()
                lines.append(f"  dentro >= {hi}: {acc.mean() * 7e3:4.0f} mil · {ok}/{n} bien "
                             f"({(acc & (dec == 'menor')).sum()} menores, {(acc & (dec == 'no')).sum()} ajenos) · "
                             f"conceptos dentro {(acc & con_si).sum()}/{con_si.sum()} · entidades {(acc & ent_si).sum()}/{ent_si.sum()} · "
                             f"fuera (<0.1) conceptos {((p < 0.1) & con_si).sum()}")
            if col:
                v = np.array([r[12] for r in te])
                lines.append(f"  conceptos sí sin ningún enlace desde el núcleo: {((v == 0) & con_si).sum()}/{con_si.sum()}")
        lines.append("")
    text = "\n".join(lines)
    (config.ROOT / "logs" / out).write_text(text)
    print(text)


# ------------------------------------------------------------------ improvement round (one round, time-boxed)
def _feats(train_rows, use_heads):
    """Builds a feature function for rows (id, title, lead, heads, wd, n_links, n_ref, n_sl)."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    emb = np.load(EMB).astype(np.float32)
    tf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=200_000)
    cv = CountVectorizer(binary=True, token_pattern=r"P\d+_Q\d+", lowercase=False, min_df=2)
    txt = lambda rs: [f"{r[1]} {r[2]}" + (f" SECCIONES {r[3]}" if use_heads else "") for r in rs]
    num = lambda rs: csr_matrix(np.array([[math.log1p(r[5]), math.log1p(r[6]), r[6] / max(1, r[5]), math.log1p(r[7])]
                                          for r in rs]) * 3)
    tf.fit(txt(train_rows)); cv.fit([r[4] for r in train_rows])
    return lambda rs: hstack([tf.transform(txt(rs)), csr_matrix(emb[[r[0] for r in rs]]),
                              cv.transform([r[4] for r in rs]), num(rs)]).tocsr()


def experiment(eval_where="split IN ('test','test2','final') AND source='random'",
               train_where="split IN ('train','train2')", out="wikiclass_round_report.txt"):
    from sklearn.linear_model import LogisticRegression
    con = connect()
    cols = "id, title, lead, COALESCE(heads,''), COALESCE(wd,''), COALESCE(n_links,0), COALESCE(n_ref,0), " \
           "COALESCE(n_sl,0), dec, fam, p_bert2"
    tr = con.execute(f"SELECT {cols} FROM art WHERE ({train_where}) AND dec IN ('si','menor','no')").fetchall()
    te = con.execute(f"SELECT {cols} FROM art WHERE ({eval_where}) AND dec IN ('si','menor','no','duda')").fetchall()
    LR = lambda: LogisticRegression(C=2, max_iter=4000, class_weight="balanced")
    probs = {}
    for heads_on in (False, True):
        X = _feats(tr, heads_on)
        A, B = X(tr), X(te)
        tag = "con secciones" if heads_on else "actual"
        probs[f"un modelo ({tag})"] = LR().fit(A, [r[8] == "si" for r in tr]).predict_proba(B)[:, 1]
        # two models: technical concepts and entities, mixed by a third that guesses the family
        pc = LR().fit(A, [r[8] == "si" and r[9] == "concepto" for r in tr]).predict_proba(B)[:, 1]
        pe = LR().fit(A, [r[8] == "si" and r[9] == "entidad" for r in tr]).predict_proba(B)[:, 1]
        fam_rows = [i for i, r in enumerate(tr) if r[9] in ("concepto", "entidad")]
        pf = LR().fit(A[fam_rows], [tr[i][9] == "entidad" for i in fam_rows]).predict_proba(B)[:, 1]
        probs[f"dos modelos ({tag})"] = (1 - pf) * pc + pf * pe
    if all(r[10] is not None for r in te):
        pb = np.array([r[10] for r in te])
        for k in list(probs):
            probs[k + " + deberta"] = (probs[k] + pb) / 2
    dec = np.array([r[8] for r in te]); fam = np.array([r[9] or "" for r in te])
    si, judged = dec == "si", dec != "duda"
    lines = [f"Evaluación: {len(te)} artículos · {si.sum()} sí ({(si & (fam == 'concepto')).sum()} conceptos)", ""]
    for name, p in probs.items():
        lines.append(f"== {name}")
        for prec_goal in (0.95, 0.9, 0.8):
            # lowest acceptance score whose accepted set keeps this precision: recall at equal precision
            best = None
            for th in np.unique(p)[::-1]:
                acc = (p >= th) & judged
                if acc.sum() >= 5 and (acc & si).sum() / acc.sum() >= prec_goal:
                    best = th
            if best is None:
                lines.append(f"  acierto >= {prec_goal:.0%}: inalcanzable")
                continue
            acc = p >= best
            res = (p >= 0.1) & ~acc
            lines.append(f"  acierto >= {prec_goal:.0%}: entran {(acc & si).sum()}/{si.sum()} sí "
                         f"(conceptos {(acc & si & (fam == 'concepto')).sum()}) · aceptados {acc.sum()} · "
                         f"reserva {res.sum()} con {(res & si).sum()} sí · nota de corte {best:.2f}")
        lines.append("")
    text = "\n".join(lines)
    (config.ROOT / "logs" / out).write_text(text)
    print(text)
