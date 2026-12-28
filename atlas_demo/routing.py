"""Deterministic routing, retained from Tech Atlas atlas/deploy.py."""

SHARDS = 14

def shard_of(cid: str) -> int:
    """FNV-1a (32 bit) of the id's UTF-8 bytes; the front Worker computes the same."""
    h = 0x811C9DC5
    for b in cid.encode():
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h % SHARDS
