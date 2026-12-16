import argparse
import json
from statistics import mean
from time import perf_counter

from .config import CARDS, DATA, REPORT
from .corpus import fingerprint, load_chunks, write_json
from .retrieval import METHODS, Retriever
from .transformations import SCHEMAS, execute_plan, make_plan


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


def ids(retriever, ranking):
    return [retriever.chunks[i]["chunk_id"] for i in ranking]


def synchronize():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn):
    synchronize()
    start = perf_counter()
    value = fn()
    synchronize()
    return value, (perf_counter() - start) * 1000


def record(retriever, question, group, method, ranking, elapsed, candidates=None, **extra):
    ranked_ids = ids(retriever, ranking)
    row = {"group": group, "method": method, "id": question["id"], "split": question["split"],
           "question": question["question"], "gold": question["gold"],
           "top_ids": ranked_ids[:5], "ms": round(elapsed, 2), **extra}
    if question["gold"]:
        row.update(metrics(ranked_ids, question["gold"], question.get("required_all", False)))
        if candidates is not None:
            matched = set(ids(retriever, candidates)) & set(question["gold"])
            row["candidate_coverage"] = (len(matched) / len(question["gold"])
                                         if question.get("required_all") else float(bool(matched)))
    return row


def summarize(rows, split, group):
    methods = {}
    for row in rows:
        if row["split"] == split and row["group"] == group:
            methods.setdefault(row["method"], []).append(row)
    result = []
    for method, items in methods.items():
        fields = ("hit_at_1", "hit_at_3", "mrr_at_5", "coverage_at_5", "ms",
                  "candidate_coverage", "searches", "valid_json", "fallback")
        summary = {"method": method, "questions": len(items)}
        for field in fields:
            values = [float(item[field]) for item in items if item.get(field) is not None]
            if values:
                summary[field] = round(mean(values), 5)
        result.append(summary)
    return result


def choose(rows, group):
    priority = {"dense": 0, "bm25": 1, "bm25_lemma": 2, "hybrid": 3, "hybrid_lemma": 4,
                "original": 0}
    def score(row):
        return (-row["hit_at_3"], -row["coverage_at_5"] if group == "transform" else 0,
                -row["mrr_at_5"], -row["hit_at_1"],
                priority.get(row["method"], 5) if group == "lexical" else row["ms"],
                row["method"])
    return min(rows, key=score)["method"]


def run(retriever, questions, groups, selected=None, progress=False):
    selected = selected or {}
    rows = []
    retriever.vectors
    for use_lemmas in (False, True):
        retriever.lexical_index(use_lemmas)
    if "rerank" in groups:
        retriever.cross_encoder.predict([("test", retriever.texts[0])])
    if "transform" in groups:
        from .config import TRANSFORM_MODEL
        from .llm import get_model
        get_model(TRANSFORM_MODEL).loaded

    for q in questions:
        if progress:
            print(f"{q['split']}: {q['id']}", flush=True)
        query = q["question"]
        if q["split"] == "diagnostic":
            result, elapsed = timed(lambda: retriever.search(query))
            rows.append(record(retriever, q, "diagnostic", "hybrid_lemma", result, elapsed))
            continue
        if "lexical" in groups and q["id"] != "Q11":
            for method in METHODS:
                if selected.get("lexical", method) != method:
                    continue
                result, elapsed = timed(lambda: retriever.search(query, method=method))
                rows.append(record(retriever, q, "lexical", method, result, elapsed))
        if "rerank" in groups and q["id"] != "Q11":
            for method in ("dense", "hybrid_lemma"):
                for depth in (3, 5, 8, 12):
                    before = f"{method}@{depth}"
                    after = f"{method}+rerank@{depth}"
                    chosen = selected.get("rerank")
                    if chosen and chosen not in (before, after):
                        continue
                    candidates, elapsed = timed(lambda: retriever.search(query, depth, method))
                    if chosen is None or chosen == before:
                        rows.append(record(retriever, q, "rerank", before, candidates, elapsed, candidates))
                    if chosen is None or chosen == after:
                        result, extra = timed(lambda: retriever.rerank(query, candidates))
                        rows.append(record(retriever, q, "rerank", after, result, elapsed + extra, candidates))
        if "transform" in groups and q["id"] != "Q08":
            for strategy in ("original", *SCHEMAS):
                if selected.get("transform", strategy) != strategy:
                    continue
                def search():
                    plan = make_plan(query, strategy)
                    ranking = execute_plan(retriever, plan, "hybrid_lemma", 5)
                    return ranking, plan
                (result, plan), elapsed = timed(search)
                rows.append(record(retriever, q, "transform", strategy, result, elapsed,
                                   searches=len(plan.searches), valid_json=plan.valid_json,
                                   fallback=plan.fallback))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Сравнение методов поиска на фиксированном корпусе")
    parser.add_argument("--group", choices=("all", "lexical", "rerank", "transform"), default="all")
    args = parser.parse_args()
    groups = ["lexical", "rerank", "transform"] if args.group == "all" else [args.group]
    chunks = load_chunks(CARDS)
    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    corpus_ids = {c["chunk_id"] for c in chunks}
    if any(not set(q["gold"]) <= corpus_ids for q in questions):
        raise ValueError("Разметка не соответствует корпусу")
    retriever = Retriever(chunks)
    rows = run(retriever, [q for q in questions if q["split"] == "dev"], groups, progress=True)
    dev = {group: summarize(rows, "dev", group) for group in groups}
    selected = {group: choose(dev[group], group) for group in groups}
    rows += run(retriever, [q for q in questions if q["split"] != "dev"], groups, selected, progress=True)
    summaries = [{"group": group, "selected": selected[group], "dev": dev[group],
                  "test": summarize(rows, "test", group)} for group in groups]
    report = {"corpus": "Резервные учебные карточки из работ №7–9", "sha256": fingerprint(chunks),
              "chunks": len(chunks), "groups": summaries, "rows": rows}
    if REPORT.is_file() and args.group != "all":
        previous = json.loads(REPORT.read_text(encoding="utf-8"))
        if previous.get("sha256") == report["sha256"]:
            report["groups"] = [g for g in previous["groups"] if g["group"] not in groups] + summaries
            report["rows"] = [r for r in previous["rows"] if r["group"] not in (*groups, "diagnostic")] + rows
    write_json(REPORT, report)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
