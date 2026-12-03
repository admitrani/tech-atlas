"""Post-build checks on dist/: internal link integrity, image URLs, language parity,
basic accessibility (lang attribute, alt text, single h1) and page weight."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter

from . import config

HREF = re.compile(r'(?:href|src)="(/(?!/)[^"#?]*)')


def run():
    dist = config.DIST
    pages = list(dist.rglob("*.html"))
    existing = {"/" + str(p.relative_to(dist)) for p in dist.rglob("*") if p.is_file()}
    broken, issues, sizes = Counter(), Counter(), []
    for p in pages:
        html = p.read_text(encoding="utf-8")
        sizes.append(len(html))
        # code examples inside articles quote markup like href="/api": not links of the page
        for u in HREF.findall(re.sub(r"<(pre|code)\b.*?</\1>", "", html, flags=re.S)):
            if u.startswith("/pagefind/"):
                continue
            target = u if not u.endswith("/") else u + "index.html"
            if target not in existing:
                broken[u] += 1
        if "/c/" in str(p) and 'http-equiv="refresh"' not in html:  # merged-entry redirect pages have no h1
            if html.count("<h1") != 1:
                issues["article without exactly one h1"] += 1
            if re.search(r"<img(?![^>]*\balt=)", html):  # alt="" is allowed: decorative images (icons, flags)
                issues["image without alt text"] += 1
            if not re.search(r'<html lang="(es|en)"', html):
                issues["missing lang"] += 1
    es = {p.parent.name for p in (dist / "es" / "c").glob("*/index.html")} if (dist / "es" / "c").exists() else set()
    en = {p.parent.name for p in (dist / "en" / "c").glob("*/index.html")} if (dist / "en" / "c").exists() else set()
    res = {"pages": len(pages), "broken_internal_links": sum(broken.values()), "broken_examples": broken.most_common(15),
           "issues": dict(issues), "es_only": sorted(es - en)[:20], "en_only": sorted(en - es)[:20],
           "max_page_kb": round(max(sizes) / 1024, 1) if sizes else 0,
           "median_page_kb": round(sorted(sizes)[len(sizes) // 2] / 1024, 1) if sizes else 0}
    config.REPORTS.mkdir(exist_ok=True)
    (config.REPORTS / "site_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if not res["broken_internal_links"] and not res["es_only"] and not res["en_only"] else 1


if __name__ == "__main__":
    sys.exit(run())
