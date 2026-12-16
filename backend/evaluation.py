def metrics(ranking, gold, required_all=False):
    gold = set(gold)
    if not gold:
        raise ValueError("Gold IDs required")
    rank = next((i for i, item in enumerate(ranking[:5], 1) if item in gold), None)
    found = set(ranking[:5]) & gold
    return {
        "hit_at_1": int(rank == 1),
        "hit_at_3": int(rank is not None and rank <= 3),
        "mrr_at_5": 1 / rank if rank else 0.0,
        "coverage_at_5": len(found) / len(gold) if required_all else float(bool(found)),
    }
