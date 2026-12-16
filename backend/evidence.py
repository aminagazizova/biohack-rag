import re

LEVEL_NAMES = {1: 'систематический обзор / метаанализ',
 2: 'РКИ',
 3: 'нерандомизированное или наблюдательное исследование',
 4: 'обзор, клинический случай, мнение',
 5: 'доклиническое (животные, in vitro)'}

TYPE_LEVEL = {'meta_analysis': 1,
 'rct': 2,
 'clinical_trial': 3,
 'observational': 3,
 'review': 4,
 'case_report': 4,
 'opinion': 4,
 'unknown': 4,
 'preclinical': 5}

TYPE_RU = {'meta_analysis': 'метаанализ / систематический обзор',
 'rct': 'РКИ',
 'clinical_trial': 'нерандомизированное испытание',
 'observational': 'наблюдательное',
 'review': 'нарративный обзор',
 'case_report': 'клинический случай',
 'opinion': 'мнение / комментарий',
 'unknown': 'тип не определён',
 'preclinical': 'доклиническое (животные / in vitro)'}

PT_RULES = [('meta_analysis', {'Systematic Review', 'Network Meta-Analysis', 'Meta-Analysis'}),
 ('rct', {'Equivalence Trial', 'Pragmatic Clinical Trial', 'Randomized Controlled Trial'}),
 ('clinical_trial',
  {'Clinical Trial',
   'Clinical Trial, Phase I',
   'Clinical Trial, Phase II',
   'Clinical Trial, Phase III',
   'Clinical Trial, Phase IV',
   'Controlled Clinical Trial'}),
 ('observational', {'Twin Study', 'Observational Study'}),
 ('case_report', {'Case Reports'}),
 ('opinion',
  {'Comment',
   'Consensus Development Conference',
   'Editorial',
   'Guideline',
   'Letter',
   'Practice Guideline'}),
 ('review', {'Review'})]

OBSERVATIONAL_MESH = {'Case-Control Studies',
 'Cohort Studies',
 'Cross-Sectional Studies',
 'Follow-Up Studies',
 'Longitudinal Studies',
 'Prospective Studies',
 'Retrospective Studies'}

KEYWORD_RULES = [('meta_analysis',
  'meta-?analy|systematic review|umbrella review|мета-?анализ|систематическ\\w* обзор'),
 ('rct',
  'randomi[sz]ed|placebo-controlled|double-blind|рандомизир|плацебо-?контрол|двойн\\w* слеп'),
 ('observational',
  'cohort|case-control|cross-sectional|observational|prospective '
  'stud|когорт|наблюдательн|случай-контроль|поперечн'),
 ('clinical_trial',
  'clinical trial|open-label|single-arm|pilot stud|клиническ\\w* испытани|пилотн'),
 ('case_report', 'case report|клиническ\\w* случа'),
 ('review', '\\breview\\b|обзор'),
 ('opinion', 'editorial|commentary|opinion|expert|мнени|блог|подкаст|рекомендуют')]

ANIMAL_RE = '\\b(mice|mouse|murine|rats?|rodents?|in vitro|cell lines?|cultured cells|zebrafish|drosophila|c\\. elegans)\\b|мыш|крыс|in vitro|клеточн\\w* культур'

HUMAN_RE = '\\b(participants?|patients?|humans?|adults?|volunteers?|subjects|women|men|children|athletes|individuals)\\b|участник|пациент|добровольц|людей|человек|спортсмен'

def keyword_type(text):
    """Тип исследования по тексту (название + абстракт / начало документа)"""
    t = (text or '').lower()
    if re.search(ANIMAL_RE, t) and (not re.search(HUMAN_RE, t)):
        return 'preclinical'
    for study_type, pattern in KEYWORD_RULES:
        if re.search(pattern, t):
            return study_type
    return 'unknown'

def classify_evidence(pub_types=(), mesh=(), text='', manual_type=''):
    """-> (study_type, evidence_level, method)"""
    if manual_type:
        if manual_type not in TYPE_LEVEL:
            raise ValueError(f'Неизвестный study_type «{manual_type}». Допустимо: {sorted(TYPE_LEVEL)}')
        return (manual_type, TYPE_LEVEL[manual_type], 'manual')
    pub_types, mesh = (set(pub_types), set(mesh))
    if pub_types or mesh:
        if 'Animals' in mesh and 'Humans' not in mesh:
            return ('preclinical', 5, 'pubmed_type')
        for study_type, names in PT_RULES:
            if pub_types & names:
                return (study_type, TYPE_LEVEL[study_type], 'pubmed_type')
        if mesh & OBSERVATIONAL_MESH:
            return ('observational', 3, 'pubmed_type')
    study_type = keyword_type(text)
    method = 'keywords' if study_type != 'unknown' else 'unknown'
    return (study_type, TYPE_LEVEL[study_type], method)
