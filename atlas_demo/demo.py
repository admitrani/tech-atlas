"""Synthetic CPU-only example; no corpus, credentials or model download."""
from .classification import train_filter, route_candidates
from .extract import lead_of
from .routing import shard_of

TECH = "A technical system uses sensors, software and automated control to process signals."
OTHER = "A fictional village hosts an annual festival and celebrates its local cultural history."

def main():
    train = [
        ("Sensor network", TECH, "si"),
        ("Control software", TECH, "si"),
        ("Signal processing", TECH, "menor"),
        ("Festival village", OTHER, "no"),
        ("Local celebration", OTHER, "no"),
        ("Regional history", OTHER, "no"),
    ]
    docs = [
        ("demo-001", "Automated sensor", TECH),
        ("demo-002", "Control signals", TECH),
        ("demo-003", "Village festival", OTHER),
        ("demo-004", "Local traditions", OTHER),
        ("demo-005", "Regional village", OTHER),
    ]
    cleaned = [(cid, title, lead_of(f'<table><tr><td>Metadata</td></tr></table><p>{lead}</p>'))
               for cid, title, lead in docs]
    predict, threshold = train_filter(train, [(t, l) for _, t, l in cleaned])
    print(f"First-pass relevance threshold: {threshold:.6f}")
    print(f"{'Title':24} {'Score':>9}  {'Candidate':>9}  Shard")
    for cid, title, score, candidate, _ in route_candidates(cleaned, predict, threshold):
        print(f"{title:24} {score:9.6f}  {str(candidate):>9}  {shard_of(cid):>5}")

if __name__ == "__main__":
    main()
