"""Publish dist/ on Cloudflare Workers, free plan (no payment method, no R2).

The free plan allows 20,000 static files per Worker and 100 Workers per account, so the site is split:

- a front Worker ("tech-atlas") serves every page except the articles from its static assets (home, lists,
  subdiscipline pages, data, styles); requests to static assets are free and unlimited;
- the article pages (~197,000 in 2026-11) are spread over SHARDS assets-only Workers ("tech-atlas-s0" …), each well under
  the 20,000-file limit, chosen by a hash of the concept id; the front Worker forwards /<lang>/c/<id>/ to the
  right one through a service binding (one billed request per article view, 100,000 a day on the free plan).

Wrangler uploads only files whose content changed, and a Worker whose files did not change is not deployed
at all, so publishing a batch of new definitions sends just those pages.

    python -m atlas.deploy [--dry]      (needs `npx wrangler login` once)
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import config

SHARDS = 14  # 10 until 2026-11-30; ~197,000 article pages after the reviewed catalogue came in
NAME = "tech-atlas"
MAX_FILES = 20_000
COMPAT = "2026-11-01"
STAGE = config.ROOT / "build" / "cloudflare"
STATE = config.DATA / "deploy_state.json"
OUT = config.DIST


def shard_of(cid: str) -> int:
    """FNV-1a (32 bit) of the id's UTF-8 bytes; the front Worker computes the same."""
    h = 0x811C9DC5
    for b in cid.encode():
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h % SHARDS


FRONT_JS = """const N = %d;
function shard(id) {
  let h = 0x811c9dc5;
  for (const b of new TextEncoder().encode(id)) { h ^= b; h = Math.imul(h, 0x01000193) >>> 0; }
  return h %% N;
}
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const m = url.pathname.match(/^\\/(es|en)\\/c\\/([^/]+)\\/?(?:index\\.html)?$/);
    if (m) {
      let id = m[2];
      try { id = decodeURIComponent(id); } catch {}
      return env["S" + shard(id)].fetch(request);
    }
    return new Response("Not found", { status: 404, headers: { "content-type": "text/plain; charset=utf-8" } });
  },
};
""" % SHARDS

SHARD_JS = """export default { fetch: (request, env) => env.ASSETS.fetch(request) };
"""


def plan() -> dict[str, list[tuple[Path, str]]]:
    """Which file goes to which Worker: {worker name: [(source, path inside its assets)]}."""
    out = {NAME: []} | {f"{NAME}-s{k}": [] for k in range(SHARDS)}
    for root, dirs, files in os.walk(OUT):
        rel_root = Path(root).relative_to(OUT)
        parts = rel_root.parts
        if parts[:1] == ("pagefind",):
            dirs[:] = []
            continue
        for f in files:
            if f.startswith("."):  # .DS_Store and other hidden files
                continue
            rel = rel_root / f
            if len(parts) >= 3 and parts[1] == "c":  # <lang>/c/<id>/index.html
                out[f"{NAME}-s{shard_of(parts[2])}"].append((Path(root) / f, str(rel)))
            else:
                out[NAME].append((Path(root) / f, str(rel)))
    return out


def digest(files: list[tuple[Path, str]]) -> str:
    h = hashlib.sha1()
    for src, rel in sorted(files, key=lambda x: x[1]):
        st = src.stat()
        h.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def stage(name: str, files: list[tuple[Path, str]], front: bool):
    """Mirror the Worker's files as hard links (no copies) plus its script and wrangler config."""
    d = STAGE / name
    pub = d / "public"
    for old in d.glob("public.old.*"):
        shutil.rmtree(old, ignore_errors=True)
    if pub.exists():
        # move it aside first: deleting in place sometimes failed ("Directory not empty", macOS adding files while
        # the tree was removed), which left this Worker undeployed
        aside = d / f"public.old.{os.getpid()}"
        pub.rename(aside)
        shutil.rmtree(aside, ignore_errors=True)
    for src, rel in files:
        dst = pub / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    (d / "worker.js").write_text(FRONT_JS if front else SHARD_JS)
    cfg = {"name": name, "main": "worker.js", "compatibility_date": COMPAT,
           "assets": {"directory": "./public", "binding": "ASSETS", "html_handling": "auto-trailing-slash",
                      "not_found_handling": "none"}}
    if front:
        cfg["services"] = [{"binding": f"S{k}", "service": f"{NAME}-s{k}"} for k in range(SHARDS)]
    else:
        cfg["workers_dev"] = False  # reachable only through the front Worker
    (d / "wrangler.json").write_text(json.dumps(cfg, indent=2))


def wrangler(name: str):
    cmd = ["npx", "--no-install", "wrangler", "deploy", "--config", str(STAGE / name / "wrangler.json")]
    subprocess.run(cmd, check=True, cwd=config.ROOT, env={**os.environ, "WRANGLER_SEND_METRICS": "false"})


def run(dry=False):
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    workers = plan()
    over = {n: len(f) for n, f in workers.items() if len(f) > MAX_FILES}
    if over:
        sys.exit(f"too many files for the free plan (max {MAX_FILES} per Worker): {over} — raise SHARDS")
    order = [n for n in workers if n != NAME] + [NAME]  # shards first: the front Worker binds to them
    for name in order:
        files = workers[name]
        dg = digest(files)
        if state.get(name) == dg:
            print(f"{name}: {len(files)} files, unchanged")
            continue
        print(f"{name}: {len(files)} files, deploying" + (" (dry run)" if dry else ""), flush=True)
        stage(name, files, front=name == NAME)
        if not dry:
            wrangler(name)
            state[name] = dg
            STATE.write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    STAGE.mkdir(parents=True, exist_ok=True)
    with open(STAGE / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one deploy at a time (hourly publish, chain, by hand)
        run(dry="--dry" in sys.argv)
