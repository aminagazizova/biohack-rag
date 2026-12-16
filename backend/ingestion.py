import argparse
import csv
import hashlib
import io
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .config import DATA, EMBED_MODEL
from .corpus import write_json
from .evidence import classify_evidence

NCBI_EMAIL = os.getenv("NCBI_EMAIL", "")
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")
OCR_ENABLED = os.getenv("BIOHACK_OCR") == "1"
OCR_LANGUAGES = os.getenv("BIOHACK_OCR_LANGUAGES", "rus+eng")

TOPICS = {'creatine': ('supplements', 'creatine supplementation'),
 'caffeine': ('supplements', 'caffeine AND (exercise performance OR endurance OR sleep)'),
 'magnesium': ('sleep', 'magnesium AND (sleep OR insomnia)'),
 'melatonin': ('sleep', 'melatonin AND (sleep onset OR insomnia OR jet lag)'),
 'vitamin_d': ('supplements',
               'vitamin D supplementation AND (fracture OR depression OR cancer OR mortality)'),
 'omega3': ('supplements', '(omega-3 OR fish oil) AND (cardiovascular OR triglycerides)'),
 'ashwagandha': ('supplements', 'ashwagandha OR withania somnifera'),
 'fasting': ('nutrition', 'intermittent fasting OR time-restricted eating'),
 'protein': ('nutrition',
             'protein supplementation AND resistance training AND (muscle mass OR hypertrophy)'),
 'hiit': ('training', 'high-intensity interval training AND (VO2max OR cardiorespiratory fitness)'),
 'cold': ('recovery',
          '(cold water immersion OR cryotherapy) AND (recovery OR muscle soreness OR hypertrophy)'),
 'sauna': ('recovery', 'sauna bathing'),
 'sleep_habits': ('sleep',
                  '(blue light OR screen time OR sleep regularity OR sleep extension) AND sleep'),
 'nad': ('longevity', 'nicotinamide mononucleotide OR nicotinamide riboside')}

TYPE_QUERIES = {'meta_analysis': ('(meta-analysis[pt] OR systematic review[pt])', 8),
 'rct': ('randomized controlled trial[pt]', 8),
 'observational': ('(observational study[pt] OR cohort studies[mh] OR case-control studies[mh])',
                   5),
 'review': ('(review[pt] NOT systematic review[pt])', 4),
 'preclinical': ('(animals[mh] NOT humans[mh])', 3)}

BASE_FILTER = 'hasabstract AND ("2000"[dp] : "2026"[dp]) AND (english[la] OR russian[la])'

EUTILS = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'

def eutils(endpoint, params):
    import requests
    params = dict(params, tool='biohack_rag')
    if NCBI_EMAIL:
        params['email'] = NCBI_EMAIL
    if NCBI_API_KEY:
        params['api_key'] = NCBI_API_KEY
    for attempt in range(4):
        try:
            response = requests.get(EUTILS + endpoint, params=params, timeout=60)
            response.raise_for_status()
            time.sleep(0.12 if NCBI_API_KEY else 0.36)
            return response.text
        except requests.RequestException as e:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)

def esearch(term, retmax):
    data = json.loads(eutils('esearch.fcgi', dict(db='pubmed', term=term, retmax=retmax, retmode='json', sort='relevance')))
    return data['esearchresult']['idlist']

def text_of(el):
    return ' '.join(''.join(el.itertext()).split()) if el is not None else ''

def parse_pubmed_xml(xml_text):
    articles = []
    for node in ET.fromstring(xml_text).iter('PubmedArticle'):
        citation = node.find('MedlineCitation')
        article = citation.find('Article')
        parts = []
        for ab in article.findall('Abstract/AbstractText'):
            label = ab.get('Label')
            parts.append(f'{label}: {text_of(ab)}' if label else text_of(ab))
        year_text = text_of(article.find('Journal/JournalIssue/PubDate/Year')) or text_of(article.find('Journal/JournalIssue/PubDate/MedlineDate')) or text_of(article.find('ArticleDate/Year'))
        year_match = re.search('\\d{4}', year_text)
        doi = next((text_of(x) for x in node.findall('PubmedData/ArticleIdList/ArticleId') if x.get('IdType') == 'doi'), '')
        articles.append(dict(pmid=text_of(citation.find('PMID')), title=text_of(article.find('ArticleTitle')), abstract='\n'.join((p for p in parts if p)), journal=text_of(article.find('Journal/Title')), year=int(year_match.group()) if year_match else None, language=text_of(article.find('Language')) or 'eng', pub_types=[text_of(x) for x in article.findall('PublicationTypeList/PublicationType')], mesh=[text_of(x) for x in citation.findall('MeshHeadingList/MeshHeading/DescriptorName')], doi=doi))
    return articles

def efetch(pmids):
    articles = []
    for i in range(0, len(pmids), 100):
        xml_text = eutils('efetch.fcgi', dict(db='pubmed', id=','.join(pmids[i:i + 100]), retmode='xml'))
        articles.extend(parse_pubmed_xml(xml_text))
    return articles

SUPPORTED = {'.pdf', '.docx', '.txt', '.md', '.csv', '.html', '.htm'}

def read_text(path):
    for encoding in ('utf-8-sig', 'cp1251'):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError('Не распознана кодировка: сохраните файл как UTF-8')

def clean(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    return re.sub('[ \\t]+', ' ', text).strip()

def table_lines(rows):
    rows = [[str(x or '').replace('\n', ' ').strip() for x in row] for row in rows]
    if not rows:
        return []
    headers = [x or f'Столбец {i + 1}' for i, x in enumerate(rows[0])]
    lines = [' | '.join(headers)]
    for row in rows[1:]:
        lines.append('; '.join((f'{(headers[i] if i < len(headers) else str(i + 1))}: {v}' for i, v in enumerate(row))))
    return lines

def parse_file(path):
    import pymupdf
    from docx import Document
    from docx.text.paragraph import Paragraph
    from docx.table import Table
    from bs4 import BeautifulSoup
    blocks = []

    def add(text, location, page=None, kind='text'):
        text = clean(text)
        if text:
            blocks.append(dict(text=text, location=location, page=page, kind=kind))
    suffix = path.suffix.lower()
    if suffix == '.pdf':
        with pymupdf.open(path) as pdf:
            for n, page in enumerate(pdf, 1):
                text = page.get_text('text', sort=True)
                if OCR_ENABLED and len(text.strip()) < 40:
                    tp = page.get_textpage_ocr(language=OCR_LANGUAGES, dpi=200, full=True)
                    text = page.get_text('text', textpage=tp, sort=True)
                add(text, f'страница {n}', page=n)
    elif suffix == '.docx':
        for n, item in enumerate(Document(path).iter_inner_content(), 1):
            if isinstance(item, Paragraph):
                add(item.text, f'блок {n}')
            elif isinstance(item, Table):
                for i, line in enumerate(table_lines([[cell.text for cell in row.cells] for row in item.rows]), 1):
                    add(line, f'таблица в блоке {n}, строка {i}', kind='table')
    elif suffix == '.csv':
        content = read_text(path)
        try:
            dialect = csv.Sniffer().sniff(content[:8192], delimiters=',;\t')
        except csv.Error:
            dialect = csv.excel
        for i, line in enumerate(table_lines(list(csv.reader(io.StringIO(content), dialect))), 1):
            add(line, f'строка {i}', kind='table')
    elif suffix in {'.html', '.htm'}:
        soup = BeautifulSoup(read_text(path), 'html.parser')
        for tag in soup(['script', 'style', 'nav', 'footer']):
            tag.decompose()
        add(soup.get_text('\n', strip=True), 'HTML')
    else:
        add(read_text(path), 'текст')
    return blocks


def collect_pubmed(cache: Path, refresh=False, limit_per_type=None) -> list[dict]:
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    discovered = {}
    for topic, (category, query) in TOPICS.items():
        for query_type, (type_filter, retmax) in TYPE_QUERIES.items():
            term = f"({query}) AND {type_filter} AND {BASE_FILTER}"
            for pmid in esearch(term, min(retmax, limit_per_type) if limit_per_type else retmax):
                discovered.setdefault(pmid, (topic, category, query_type))
    articles = []
    for article in efetch(list(discovered)):
        if not article["abstract"]:
            continue
        topic, category, query_type = discovered[article["pmid"]]
        articles.append({**article, "topic": topic, "category": category,
                         "query_type": query_type, "fetched_at": time.strftime("%Y-%m-%d")})
    if not articles:
        raise ValueError("PubMed не вернул публикаций с абстрактами")
    write_json(cache, articles)
    return articles


def article_document(article: dict) -> dict:
    typ, level, method = classify_evidence(article["pub_types"], article["mesh"],
                                          article["title"] + "\n" + article["abstract"])
    return {
        "source": f"PMID:{article['pmid']}", "title": article["title"], "pmid": article["pmid"],
        "year": article["year"], "journal": article["journal"], "topic": article["topic"],
        "category": article["category"], "language": article["language"], "study_type": typ,
        "evidence_level": level, "evidence_method": method, "evidence_certainty": "GRADE не оценён",
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{article['pmid']}/",
        "checked_at": article.get("fetched_at"), "pub_types": article["pub_types"],
        "blocks": [{"text": article["title"] + "\n\n" + article["abstract"],
                    "location": "абстракт", "page": None, "kind": "abstract"}],
    }


def local_documents(directory: Path) -> list[dict]:
    if not directory.is_dir():
        raise ValueError(f"Нет папки: {directory}")
    meta_path = directory / "sources.csv"
    rows = []
    if meta_path.is_file():
        with meta_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    documents = []
    for row in rows:
        path = (directory / row["source"]).resolve()
        if not path.is_relative_to(directory.resolve()) or path == meta_path.resolve():
            raise ValueError(f"Недопустимый путь: {row['source']}")
        if path.suffix.lower() not in SUPPORTED:
            raise ValueError(f"Неподдерживаемый формат: {path.name}")
        if not row.get("url") or not row.get("title"):
            raise ValueError(f"Укажите название и ссылку на научный источник: {path.name}")
        blocks = parse_file(path)
        if not blocks:
            raise ValueError(f"Не удалось извлечь текст: {path.name}")
        typ, level, method = classify_evidence(text=row["title"] + "\n" +
            "\n".join(b["text"] for b in blocks)[:4000], manual_type=row.get("study_type", ""))
        documents.append({**row, "source": path.relative_to(directory.resolve()).as_posix(),
                          "study_type": typ, "evidence_level": level, "evidence_method": method,
                          "evidence_certainty": "GRADE не оценён", "blocks": blocks})
    return documents


def make_chunks(documents: list[dict], tokenizer, size=320, overlap=50) -> list[dict]:
    if not 0 <= overlap < size <= 400:
        raise ValueError("Необходимо 0 <= overlap < size <= 400")
    result, seen = [], set()
    for doc in documents:
        metadata = {k: v for k, v in doc.items() if k != "blocks"}
        for block_id, block in enumerate(doc["blocks"]):
            text = block["text"]
            offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            pos = 0
            while pos < len(offsets):
                end = min(pos + size, len(offsets))
                while end > pos:
                    fragment = text[offsets[pos][0]:offsets[end - 1][1]].strip()
                    tokens = len(tokenizer("passage: " + fragment)["input_ids"])
                    if fragment and tokens <= 512:
                        break
                    end -= 1
                if end <= pos:
                    raise ValueError(f"Невозможно разбить документ: {doc['source']}")
                digest = hashlib.sha256(fragment.encode()).hexdigest()
                key = (doc["source"], digest)
                if key not in seen:
                    seen.add(key)
                    uid = hashlib.sha256(f"{doc['source']}:{block_id}:{pos}:{end}:{digest}".encode()).hexdigest()[:20]
                    result.append({**metadata, **block, "text": fragment, "chunk_id": uid, "tokens": tokens})
                if end == len(offsets):
                    break
                pos = max(pos + 1, end - overlap)
    return result


def main():
    parser = argparse.ArgumentParser(description="Сбор и индексация научных публикаций")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--limit-per-type", type=int, choices=range(1, 9))
    parser.add_argument("--local", type=Path)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--output", type=Path, default=DATA / "chunks.json")
    args = parser.parse_args()
    documents = [] if args.local_only else [
        article_document(a) for a in collect_pubmed(DATA / "pubmed_cache.json", args.refresh, args.limit_per_type)]
    if args.local:
        documents += local_documents(args.local)
    if not documents:
        parser.error("Нет документов")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL, use_fast=True)
    chunks = make_chunks(documents, tokenizer)
    if not chunks:
        raise ValueError("Нет фрагментов для индексации")
    write_json(args.output, chunks)
    print(f"Документов: {len(documents)}; фрагментов: {len(chunks)}; файл: {args.output}")


if __name__ == "__main__":
    main()
