"""Verify the least similar legacy concept ↔ Wikidata links with the local model and undo wrong ones."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from . import config, db, llm, wiki


def run(n=300):
    con = db.connect()
    sim = json.loads((config.ROOT / "logs" / "resolution_similarity.json").read_text())
    ids = sorted(sim, key=sim.get)[:n]
    rows = {r["id"]: dict(r) for r in con.execute(
        f"SELECT id, title_es, title_en, def_es, def_en, qid FROM concepts WHERE id IN ({','.join('?' * len(ids))})", ids)}
    ents = wiki.sparql_entities([r["qid"] for r in rows.values() if r["qid"]])

    def check(r):
        e = ents.get(r["qid"], {})
        p = (f"Encyclopedia concept: \"{r['title_es']}\" — {r['def_es'] or r['def_en']}\n"
             f"Wikidata item: \"{wiki.label(e, 'en')}\" — {wiki.desc(e, 'en') or wiki.desc(e, 'es') or ''}\n"
             "Do both denote exactly the same thing (same meaning and field)? Reply JSON {\"same\": true|false}.")
        try:
            return r, bool(llm.chat_json(p, model=llm.FAST, stage="verify", concept_id=r["id"], max_tokens=15).get("same", True))
        except Exception:
            return r, True

    bad = []
    with ThreadPoolExecutor(3) as ex:
        for r, same in ex.map(check, rows.values()):
            if not same:
                bad.append(r)
    with db.tx(con):
        for r in bad:
            con.execute("UPDATE concepts SET qid=NULL, enwiki=NULL, eswiki=NULL, importance=0, "
                        "notes=json_set(COALESCE(notes,'{}'),'$.rejected_qid',?) WHERE id=?", (r["qid"], r["id"]))
            con.execute("DELETE FROM sources WHERE concept_id=? AND role IN ('encyclopedia','facts','official','paper')",
                        (r["id"],))
            con.execute("DELETE FROM articles WHERE concept_id=? AND status IN ('compiled','review')", (r["id"],))
            con.execute("DELETE FROM jobs WHERE concept_id=? AND stage='research'", (r["id"],))
            con.execute("DELETE FROM media WHERE concept_id=?", (r["id"],))
    print(f"checked {len(rows)}; wrong links undone: {len(bad)}")
    for r in bad:
        print(f"  {r['title_es']} ✗ {r['qid']}")


if __name__ == "__main__":
    run()
