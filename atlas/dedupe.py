"""Remove duplicates and disambiguate homonyms.

1. Two concepts pointing to the same Wikipedia article are the same concept: merge into the older/legacy one
   (aliases, sources, media and relations move to the survivor).
2. Two different concepts with the same visible title (e.g. "Array" the data structure vs "Array" the data type)
   keep separate entries but show Wikipedia's own disambiguated title ("Array (data structure)").
"""
from __future__ import annotations

from collections import defaultdict

from . import db


def merge(con, keep: str, drop: str):
    con.execute("UPDATE concepts SET status='merged', merged_into=?, qid=NULL WHERE id=?", (keep, drop))
    for table in ("sources", "aliases", "media"):
        con.execute(f"UPDATE OR IGNORE {table} SET concept_id=? WHERE concept_id=?", (keep, drop))
        con.execute(f"DELETE FROM {table} WHERE concept_id=?", (drop,))
    con.execute("UPDATE OR IGNORE relations SET src=? WHERE src=?", (keep, drop))
    con.execute("UPDATE OR IGNORE relations SET dst=? WHERE dst=?", (keep, drop))
    con.execute("DELETE FROM relations WHERE src=? OR dst=? OR src=dst", (drop, drop))
    con.execute("DELETE FROM articles WHERE concept_id=?", (drop,))


def run():
    con = db.connect()
    rows = [dict(r) for r in con.execute("SELECT id, origin, enwiki, eswiki, title_en, title_es, importance, created_at "
                                         "FROM concepts WHERE status='accepted'")]
    order = {"legacy": 0, "foundation": 1, "seed": 2, "wikipedia": 3, "acm": 4}
    by_page = defaultdict(list)
    for r in rows:
        if r["enwiki"]:
            by_page[r["enwiki"]].append(r)
    merged = 0
    with db.tx(con):
        for page, group in by_page.items():
            if len(group) < 2:
                continue
            group.sort(key=lambda r: (order.get(r["origin"], 9), -(r["importance"] or 0), r["created_at"] or 0))
            for dup in group[1:]:
                merge(con, group[0]["id"], dup["id"])
                merged += 1
    rows = [dict(r) for r in con.execute("SELECT id, enwiki, eswiki, title_en, title_es FROM concepts WHERE status='accepted'")]
    fixed = 0
    with db.tx(con):
        for lang, tcol, wcol in (("en", "title_en", "enwiki"), ("es", "title_es", "eswiki")):
            by_title = defaultdict(list)
            for r in rows:
                t = r[tcol] or (r["title_en"] if lang == "es" else None)
                if t:
                    by_title[t.strip().lower()].append(r)
            for t, group in by_title.items():
                if len(group) < 2:
                    continue
                for r in group:
                    page = r[wcol] or (r["enwiki"] if lang == "es" else None)
                    if page and page.lower() != t:  # Wikipedia's own disambiguated title
                        con.execute(f"UPDATE concepts SET {tcol}=? WHERE id=?", (page, r["id"]))
                        fixed += 1
    print(f"duplicates merged: {merged}; homonym titles disambiguated: {fixed}")


if __name__ == "__main__":
    run()
