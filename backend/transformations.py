import json
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .config import TRANSFORM_MODEL
from .llm import get_model
from .retrieval import rrf

Strategy = Literal["original", "rewriting", "expansion", "multi_query", "decomposition", "hyde"]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Rewrite(Strict):
    query: ShortText


class Expansion(Strict):
    terms: list[ShortText] = Field(min_length=1, max_length=6)


class MultiQuery(Strict):
    queries: list[ShortText] = Field(min_length=1, max_length=4)


class Decomposition(Strict):
    subquestions: list[ShortText] = Field(min_length=1, max_length=4)


class Hyde(Strict):
    passage: ShortText


SCHEMAS = {"rewriting": Rewrite, "expansion": Expansion, "multi_query": MultiQuery,
           "decomposition": Decomposition, "hyde": Hyde}
INSTRUCTIONS = {
    "rewriting": "Уточни формулировку для научного поиска. Сохрани смысл, числа, отрицания и названия.",
    "expansion": "Добавь синонимы и английские поисковые термины. Не добавляй новые числа или факты.",
    "multi_query": "Создай 2–4 различных формулировки того же вопроса, сохраняя смысл и ограничения.",
    "decomposition": "Раздели вопрос на независимые поисковые подвопросы, сохраняя все его части.",
    "hyde": "Напиши гипотетический фрагмент научной статьи для поиска, без дозировок и медицинских советов.",
}


@dataclass
class Plan:
    searches: list[tuple[str, str]]
    fallback: bool = False
    valid_json: bool | None = None
    raw: str = ""


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text))


def identifiers(text: str) -> set[str]:
    return set(re.findall(r"\b(?:vital|grade|pmid|gardiner)\b", text.lower()))


def parse_plan(question: str, strategy: Strategy, raw: str) -> Plan:
    original = [("base", question)]
    if strategy == "original":
        return Plan(original)
    try:
        cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw.strip(), flags=re.I)
        payload = SCHEMAS[strategy].model_validate_json(cleaned)
    except (ValidationError, ValueError):
        return Plan(original, True, False, raw)
    if isinstance(payload, Rewrite):
        if numbers(question) != numbers(payload.query) or not identifiers(question) <= identifiers(payload.query):
            return Plan(original, True, True, raw)
        searches = [("base", payload.query)]
    elif isinstance(payload, Expansion):
        expansion = " ".join(payload.terms)
        if not numbers(expansion) <= numbers(question):
            return Plan(original, True, True, raw)
        searches = [("base", question + " " + expansion)]
    elif isinstance(payload, Hyde):
        searches = original + [("dense_hyde", payload.passage)]
    else:
        entries = payload.queries if isinstance(payload, MultiQuery) else payload.subquestions
        searches = original + [("base", entry) for entry in entries]
    return Plan(list(dict.fromkeys(searches)), False, True, raw)


def make_plan(question: str, strategy: Strategy) -> Plan:
    if strategy == "original":
        return Plan([("base", question)])
    schema = SCHEMAS[strategy]
    system = ("Ты преобразуешь запросы для научного поиска. Не отвечай на вопросы, не назначай лечение. "
              "Верни только JSON указанной структуры. " + INSTRUCTIONS[strategy] + "\n" +
              json.dumps(schema.model_json_schema(), ensure_ascii=False))
    raw = get_model(TRANSFORM_MODEL).generate(system, question)
    return parse_plan(question, strategy, raw)


def execute_plan(retriever, plan: Plan, method: str, k: int, candidates=None, backend="numpy") -> list[int]:
    rankings = []
    for kind, query in plan.searches:
        if kind == "dense_hyde":
            ranking = retriever.dense(query, max(k, 12), candidates, backend, hyde=True)
        else:
            ranking = retriever.search(query, max(k, 12), method, candidates, backend)
        rankings.append(ranking)
    return rankings[0][:k] if len(rankings) == 1 else rrf(rankings, k)
