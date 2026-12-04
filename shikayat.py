"""
SHIKAYAT - an NLP civic complaint system with a Citizen side and a Government side.
Mini project for Natural Language Processing (24CSE154), BNMIT.

THE PROBLEM
    People see broken streetlights, garbage piles, water cuts and potholes every day,
    but most never report them because they don't know:
        1. WHICH department handles it
        2. HOW to write a proper complaint
        3. WHETHER it's urgent enough to call right away
        4. WHAT happened to it after they reported it
    And on the other side, officers get the same problem reported many times, in messy text,
    with no idea which complaints are the most urgent.

THE SOLUTION (end to end)
    CITIZEN types a complaint in plain words (spelling mistakes are fine)
        -> NLP pipeline (every step is from the syllabus):
             tokenize -> spell-correct -> remove stop words -> stem -> n-grams     (Module 1, 2)
             -> TF-IDF + Naive Bayes with Laplace smoothing picks the department   (Module 2, 3)
             -> regex information extraction: location, duration, urgency          (Module 1, 4)
        -> saved with a reference number (e.g. SHK-0007), formal letter generated
        -> sent via Email / WhatsApp, or downloaded
    GOVERNMENT officer logs in
        -> complaints sorted by urgency, filters, search engine                     (Module 4 IR)
        -> duplicate detection with cosine similarity                               (Module 3)
        -> trending issues from bigram counts                                       (Module 2)
        -> updates status and replies; the citizen sees it on their tracking page
        -> reassigns a wrong department, and the model RETRAINS on the correction

HOW TO RUN
    pip install -r requirements.txt
    python shikayat.py              -> web app at http://localhost:8000 (officer password: officer123)
    python shikayat.py --demo       -> analyse sample complaints in the terminal
    python shikayat.py --evaluate   -> accuracy, precision/recall, confusion matrix
    python -m unittest -v           -> run the tests in test_shikayat.py
    Deployment on Render: see README.md.

FILE LAYOUT
    1. Knowledge base      (departments, training corpus, danger words)
    2. NLP pipeline        (functions tagged with their syllabus module)
    3. Model training      (TF-IDF + Naive Bayes, evaluation, learning from corrections)
    4. Database            (SQLite - saves every complaint)
    5. Web pages           (landing, citizen side, government side)
    6. Web server          (routes + officer login)
    7. Entry point
"""

import hashlib
import html
import io
import os
import re
import secrets
import sqlite3
import sys
import traceback
import webbrowser
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

ON_VERCEL = bool(os.environ.get("VERCEL"))
ON_HTTPS_HOST = ON_VERCEL or bool(os.environ.get("RENDER"))   # both serve the app over HTTPS only

# Storage: a hosted Postgres database if DATABASE_URL (or Vercel's POSTGRES_URL) is set,
# otherwise a local SQLite file. Serverless hosts only allow writing to /tmp.
DATABASE_URL = os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or ""
USE_POSTGRES = DATABASE_URL.startswith(("postgres://", "postgresql://"))
DATABASE_FILE = os.environ.get("DATABASE_FILE") or ("/tmp/shikayat.db" if ON_VERCEL else "shikayat.db")

# Cloud hosts (Render, Railway, etc.) tell the app which port to use via the PORT variable.
PORT = int(os.environ.get("PORT", 8000))
RUNNING_IN_CLOUD = "PORT" in os.environ

IST = timezone(timedelta(hours=5, minutes=30), "IST")   # cloud servers run on UTC

# Password for the government portal. Set GOV_PASSWORD on your host to change it.
GOV_PASSWORD = os.environ.get("GOV_PASSWORD", "officer123")


# ===========================================================================
# 1. KNOWLEDGE BASE
#    Departments and helplines are Bengaluru defaults - edit for your own city.
# ===========================================================================

DEPARTMENTS = {
    "water":       {"name": "BWSSB (Water Supply & Sewerage)", "helpline": "1916"},
    "electricity": {"name": "BESCOM (Electricity)",            "helpline": "1912"},
    "roads":       {"name": "BBMP - Roads & Infrastructure",   "helpline": "1533"},
    "garbage":     {"name": "BBMP - Solid Waste Management",   "helpline": "1533"},
    "streetlight": {"name": "BBMP - Streetlights",             "helpline": "1533"},
    "traffic":     {"name": "Traffic Police",                  "helpline": "112"},
}

STATUSES = ["Open", "In Progress", "Resolved"]

# Small labelled dataset the model starts with. User corrections get added on top.
TRAINING_DATA = [
    # water
    ("no water supply in our area since morning", "water"),
    ("tap water is dirty and smells bad", "water"),
    ("pipeline burst and water is flooding the road", "water"),
    ("sewage overflowing from the drain manhole", "water"),
    ("we have not received cauvery water for days", "water"),
    ("water pressure is very low in the building", "water"),
    ("drainage blocked and sewage water entering houses", "water"),
    # electricity
    ("power cut for the last six hours", "electricity"),
    ("no electricity in our street since last night", "electricity"),
    ("transformer is making noise and sparking", "electricity"),
    ("electric wire hanging low and touching the tree", "electricity"),
    ("frequent voltage fluctuation damaged my fridge", "electricity"),
    ("current keeps going on and off every few minutes", "electricity"),
    ("live wire fell on the road after the rain", "electricity"),
    ("transformer blast near our house", "electricity"),
    ("electric pole is sparking near the bus stop", "electricity"),
    # roads
    ("huge pothole on the main road causing accidents", "roads"),
    ("road is completely broken after the rain", "roads"),
    ("footpath is damaged and people are tripping", "roads"),
    ("road was dug up for work and never repaired", "roads"),
    ("speed breaker is too high and unmarked", "roads"),
    ("manhole cover missing on the road", "roads"),
    ("tarring work left half done on our street", "roads"),
    # garbage
    ("garbage not collected for a week", "garbage"),
    ("waste piled up on the corner and stinking", "garbage"),
    ("people are dumping trash on the empty plot", "garbage"),
    ("garbage truck has not come to our lane", "garbage"),
    ("someone is burning waste and the smoke is terrible", "garbage"),
    ("dead animal lying on the road and smelling", "garbage"),
    ("overflowing dustbin attracting dogs and flies", "garbage"),
    # streetlight
    ("streetlight not working on our road", "streetlight"),
    ("street lamps are off and the area is dark at night", "streetlight"),
    ("lamp post light keeps flickering", "streetlight"),
    ("the whole stretch has no lights and feels unsafe at night", "streetlight"),
    ("street light stays on during the day wasting power", "streetlight"),
    ("broken light pole near the bus stop", "streetlight"),
    # traffic
    ("signal is not working and there is a traffic jam", "traffic"),
    ("cars parked illegally blocking the gate", "traffic"),
    ("vehicles driving on the wrong side every day", "traffic"),
    ("bikes riding on the footpath dangerously", "traffic"),
    ("heavy traffic congestion near the junction every evening", "traffic"),
    ("trucks parked on the road blocking the lane", "traffic"),
    # --- more examples (more data = better accuracy) ---
    ("water tanker has not come and taps are dry", "water"),
    ("borewell water is yellow and muddy", "water"),
    ("contaminated drinking water making people sick", "water"),
    ("water leaking from the main pipe for days", "water"),
    ("open drain overflowing near our house", "water"),
    ("water supply timing changed and we get water only at midnight", "water"),
    ("no drinking water in the apartment", "water"),
    ("power outage in the whole layout", "electricity"),
    ("meter is showing a wrong electricity bill reading", "electricity"),
    ("electricity keeps tripping in the evening", "electricity"),
    ("no power since the storm", "electricity"),
    ("sparks coming from the electric pole", "electricity"),
    ("electric box door open with exposed wires", "electricity"),
    ("load shedding every day without notice", "electricity"),
    ("deep potholes filled with rain water", "roads"),
    ("road caved in near the metro work", "roads"),
    ("broken road with loose gravel and stones", "roads"),
    ("footpath tiles are broken and uneven", "roads"),
    ("road not repaired after cable laying", "roads"),
    ("big crater in the middle of the road", "roads"),
    ("road surface damaged and full of cracks", "roads"),
    ("garbage dumped next to the school", "garbage"),
    ("waste collector has not come for days", "garbage"),
    ("plastic waste thrown in the lake area", "garbage"),
    ("rotting food waste on the street", "garbage"),
    ("debris and construction waste dumped on the road", "garbage"),
    ("garbage bins are overflowing in the market", "garbage"),
    ("nobody is collecting the trash from our street", "garbage"),
    ("street lights not working for a week", "streetlight"),
    ("pitch dark road because all lamps are broken", "streetlight"),
    ("light on the pole is fused", "streetlight"),
    ("no street lighting in the park area at night", "streetlight"),
    ("only one street light working on the entire road", "streetlight"),
    ("street lamp bulb needs replacement", "streetlight"),
    ("dark lane with no lamp posts working", "streetlight"),
    ("traffic signal stuck on red", "traffic"),
    ("auto rickshaws blocking the bus stop", "traffic"),
    ("double parking causing traffic jam", "traffic"),
    ("no traffic police at the busy junction", "traffic"),
    ("cars honking and blocking the ambulance route", "traffic"),
    ("illegal parking on both sides of the road", "traffic"),
    ("vehicles jumping the signal near school", "traffic"),
]

# Words that make a complaint urgent, with how much each one adds to the score.
DANGER_WORDS = {
    "spark": 3, "fire": 3, "live wire": 3, "shock": 3, "electrocut": 3,
    "accident": 3, "injured": 3, "fell": 2, "child": 2, "kids": 2, "school": 2,
    "flood": 2, "burst": 2, "missing": 2, "unsafe": 2, "dangerous": 2,
    "elderly": 1, "hospital": 2, "night": 1, "dark": 1, "smell": 1, "stink": 1,
}


# ===========================================================================
# 2. NLP PIPELINE
#    Every function is tagged with the syllabus topic it implements
#    (Course 24CSE154 - Natural Language Processing, BNMIT).
# ===========================================================================

STEMMER = PorterStemmer()


# ---------- Module 1: Word-level analysis ----------------------------------

def tokenize(text):
    """[Module 1 - Regular expressions, Tokenization]
    Split text into lowercase word tokens. 'Pot-hole near 5th Block!' -> ['pot', 'hole', 'near', '5th', 'block']"""
    return re.findall(r"[a-z0-9]+", text.lower())


def edit_distance(a, b):
    """[Module 1 - Spelling error detection: minimum edit distance (Levenshtein)]
    Fewest insertions, deletions or substitutions needed to turn word a into word b.
    Dynamic programming: row[j] holds the distance between a[:i] and b[:j]."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,                        # delete char_a
                current[j - 1] + 1,                     # insert char_b
                previous[j - 1] + (char_a != char_b),   # substitute (free if same)
            ))
        previous = current
    return previous[-1]


# Everyday words that aren't in the training sentences, so spell-check leaves them alone.
EVERYDAY_WORDS = """
help please urgent urgently family parents mother father people residents house home building
apartment area locality street lane road city ward gone going come came still again today
week weeks month months days hours morning evening everyone nobody someone suffering struggling
problem issue complaint attacking attack stray dogs dog cows biting bite noise loud since monday
tuesday wednesday thursday friday saturday sunday sir madam kindly immediately request
three four five seven eight nine eleven twelve fifteen twenty hundred
""".split()


def build_vocabulary():
    """[Module 1 - Corpus] Word frequencies from our training corpus (+ everyday words):
    this is the 'dictionary' the spell-checker trusts."""
    vocabulary = Counter(word for sentence, _ in TRAINING_DATA for word in tokenize(sentence))
    vocabulary.update(EVERYDAY_WORDS)
    return vocabulary


VOCABULARY = build_vocabulary()
KNOWN_STEMS = {STEMMER.stem(word) for word in VOCABULARY}   # 'accident' is fine if 'accidents' is known


def proper_nouns(text):
    """Capitalised words that are not at the start of a sentence, e.g. 'Silk Board' -> {'silk', 'board'}.
    These are usually place names, so the spell-checker must not 'correct' them."""
    return {m.group(1).lower() for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-zA-Z]+)", text.strip())}


def correct_spelling(tokens, keep=()):
    """[Module 1 - Spelling error detection and correction]
    A word is treated as a spelling error if it (and its stem) is not in the vocabulary.
    It is replaced by the closest vocabulary word by edit distance, if that word starts with
    the same letter and is close enough (1 edit for words up to 7 letters, 2 for longer ones).
    Ties go to the more frequent word. Returns corrected tokens + (wrong, fixed) pairs."""
    corrected, fixes = [], []
    for token in tokens:
        looks_fine = (token in VOCABULARY or STEMMER.stem(token) in KNOWN_STEMS
                      or token in keep or len(token) < 5 or not token.isalpha())
        if looks_fine:
            corrected.append(token)
            continue
        max_distance = 1 if len(token) <= 7 else 2
        candidates = [(edit_distance(token, word), -count, word) for word, count in VOCABULARY.items()
                      if word[0] == token[0] and abs(len(word) - len(token)) <= max_distance]
        best = min(candidates) if candidates else (99, 0, token)
        if best[0] <= max_distance:
            corrected.append(best[2])
            fixes.append((token, best[2]))
        else:
            corrected.append(token)  # unknown word (probably a name) - keep it as it is
    return corrected, fixes


def remove_stop_words(tokens):
    """[Module 1 - Removal of stop words] Drop common words like 'the', 'is', 'and' that carry no topic."""
    return [t for t in tokens if t not in ENGLISH_STOP_WORDS]


def stem(tokens):
    """[Module 1 - Stemming, Morphological parsing] 'flooding', 'flooded', 'floods' -> 'flood'"""
    return [STEMMER.stem(t) for t in tokens]


def preprocess(text):
    """The full Module-1 pipeline. Returns every intermediate step so it can be shown in the UI."""
    tokens = tokenize(text)
    spelled, fixes = correct_spelling(tokens, keep=proper_nouns(text))
    content = remove_stop_words(spelled)
    stems = stem(content)
    return {"tokens": tokens, "fixes": fixes, "content": content, "stems": stems}


# ---------- Module 2: N-grams ---------------------------------------------

def ngrams(tokens, n):
    """[Module 2 - N-grams] ['street', 'light', 'broken'] with n=2 -> ['street light', 'light broken']"""
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def features(text):
    """What the classifier 'sees': stemmed unigrams + bigrams (Module 1 + Module 2)."""
    stems = preprocess(text)["stems"]
    return stems + ngrams(stems, 2)


def trending_issues(texts, top=5):
    """[Module 2 - N-gram frequency] Most repeated 2-word phrases across complaints,
    e.g. 'street light' x 6 tells officers what the city is complaining about most."""
    counts = Counter()
    for text in texts:
        words = [w for w in preprocess(text)["content"] if w.isalpha()]  # skip '4th', PIN codes
        counts.update(set(ngrams(words, 2)))  # set(): count each complaint once
    return [(phrase, n) for phrase, n in counts.most_common(top) if n > 1]


# ---------- Module 3: Lexical semantics ------------------------------------
# The department classifier itself (TF-IDF + Naive Bayes) is built in section 3.

def find_similar(text, others, threshold=0.35):
    """[Module 3 - TF-IDF vectors, Cosine similarity] Duplicate detection.
    Turns complaints into TF-IDF vectors and returns the ones pointing in a similar direction.
    others = list of (id, text). Returns [(id, similarity), ...] best first."""
    if not others:
        return []
    # IDF weights are learned from the whole training corpus, so rare words like 'garbage'
    # count for more than common ones like 'road', even when comparing just two complaints.
    vectorizer = TfidfVectorizer(analyzer=features).fit([s for s, _ in TRAINING_DATA] + [text] + [t for _, t in others])
    matrix = vectorizer.transform([text] + [t for _, t in others])
    similarities = cosine_similarity(matrix[0], matrix[1:])[0]
    matches = [(cid, float(s)) for (cid, _), s in zip(others, similarities) if s >= threshold]
    return sorted(matches, key=lambda m: m[1], reverse=True)


# ---------- Module 4: Information extraction & retrieval -------------------

def find_duration_in_days(text):
    """[Module 4 - Information extraction] '3 days', 'two weeks', 'since yesterday' -> number of days."""
    number_words = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
                    "five": 5, "six": 6, "seven": 7, "ten": 10}
    unit_in_days = {"hour": 1 / 24, "day": 1, "week": 7, "month": 30}

    match = re.search(r"\b(\d+|a|an|one|two|three|four|five|six|seven|ten)\s+(hour|day|week|month)s?\b", text.lower())
    if match:
        amount = match.group(1)
        amount = int(amount) if amount.isdigit() else number_words[amount]
        return amount * unit_in_days[match.group(2)]
    if "yesterday" in text.lower() or "last night" in text.lower():
        return 1
    return 0


def detect_urgency(text):
    """[Module 4 - Information extraction] Score urgency from danger words + duration."""
    lowered = text.lower()
    reasons = [word for word in DANGER_WORDS if word in lowered]
    score = sum(DANGER_WORDS[word] for word in reasons)

    days = find_duration_in_days(text)
    if days >= 7:
        score += 3
        reasons.append(f"ongoing for ~{int(days)} days")
    elif days >= 2:
        score += 2
        reasons.append(f"ongoing for ~{int(days)} days")

    level = "HIGH" if score >= 5 else "MEDIUM" if score >= 2 else "LOW"
    return level, reasons


def extract_location(text):
    """[Module 4 - Information extraction from unstructured text, using Module 1 regular expressions]
    Finds 'near X', 'opposite X', 'at X' followed by Capitalised words, plus 6-digit PIN codes."""
    pin = re.search(r"\b(5\d{5})\b", text)  # Karnataka PIN codes start with 5
    place = re.search(
        r"\b(?:near|opposite|beside|behind|in|at|on)\s+"
        r"((?:[A-Z0-9][\w'.-]*\s?){1,5})",        # 1-5 Capitalised words after the cue word
        text,
    )
    parts = []
    if place:
        parts.append(re.sub(r"\s*\b5\d{5}\b", "", place.group(1)).strip())  # PIN is shown separately
    if pin:
        parts.append(f"PIN {pin.group(1)}")
    return ", ".join(p for p in parts if p) or "Not mentioned"


def search_complaints(query, complaints, top=20):
    """[Module 4 - Information retrieval: indexing, stop-word removal, stemming,
                   Boolean model + Vector space model]
    1. Build an INVERTED INDEX: stem -> set of complaint ids containing it.
    2. BOOLEAN retrieval: keep complaints that contain at least one query stem.
    3. VECTOR SPACE ranking: sort those by TF-IDF cosine similarity to the query."""
    index = defaultdict(set)
    for c in complaints:
        for s in preprocess(c["text"])["stems"]:
            index[s].add(c["id"])

    query_stems = preprocess(query)["stems"]
    matching_ids = set().union(*(index.get(s, set()) for s in query_stems)) if query_stems else set()
    matching = [c for c in complaints if c["id"] in matching_ids]

    ranked = find_similar(query, [(c["id"], c["text"]) for c in matching], threshold=0.0)
    by_id = {c["id"]: c for c in matching}
    return [by_id[cid] for cid, _ in ranked[:top]]


# ---------- Module 4: Text generation of the formal letter -----------------

def write_formal_letter(complaint):
    """Fill a template with everything the pipeline extracted."""
    dept = DEPARTMENTS[complaint["department"]]
    return f"""To,
The Officer in Charge,
{dept['name']}

Date: {complaint['created_at'][:10]}
Reference: {reference_id(complaint['id'])}
Subject: Complaint regarding a civic issue at {complaint['location']}

Respected Sir/Madam,

I would like to bring the following issue to your attention:

    "{complaint['text'].strip()}"

Location : {complaint['location']}
Priority : {complaint['urgency']}

I kindly request you to look into this matter and take action at the earliest.
Please share a complaint reference number for follow-up.

Thank you,
{complaint['name'] or '[Your Name]'}
{complaint['phone'] or '[Your Phone Number]'}"""


# ---------- Putting it together ---------------------------------------------

def classify_department(model, text):
    """[Module 3 - Text classification] Predict the department and the model's probability for it.
    If the second-best department is almost as likely (within 30%), return it too so an officer can check."""
    probabilities = model.predict_proba([text])[0]
    ranked = sorted(zip(model.classes_, probabilities), key=lambda x: x[1], reverse=True)
    (best, p_best), (second, p_second) = ranked[0], ranked[1]
    runner_up = second if p_best < 1.3 * p_second else ""
    return best, float(p_best), runner_up


def analyse(model, text):
    """Run the whole pipeline on one complaint and return everything as a dictionary."""
    department, confidence, runner_up = classify_department(model, text)
    urgency, reasons = detect_urgency(text)
    steps = preprocess(text)
    return {
        "department": department,
        "confidence": confidence,
        "runner_up": runner_up,
        "urgency": urgency,
        "reasons": ", ".join(reasons),
        "location": extract_location(text),
        "spelling": ", ".join(f"{wrong} → {right}" for wrong, right in steps["fixes"]),
    }


# ===========================================================================
# 3. MODEL TRAINING  - TF-IDF + Multinomial Naive Bayes
#    [Module 3 - TF-IDF vectorisation, Bayesian classification]
#    [Module 2 - Laplace (add-one) smoothing: alpha=1.0]
# ===========================================================================

def build_model():
    return make_pipeline(
        TfidfVectorizer(analyzer=features),   # our own Module-1/2 pipeline produces the terms
        MultinomialNB(alpha=1.0),             # alpha=1.0 is Laplace add-one smoothing
    )


def all_training_examples():
    """Base dataset + corrections officers have made through the government portal."""
    examples = list(TRAINING_DATA)
    with connect() as db:
        examples += [(row["text"], row["department"]) for row in db.execute("SELECT * FROM corrections")]
    return examples


def train_classifier():
    examples = all_training_examples()
    model = build_model()
    model.fit([s for s, _ in examples], [label for _, label in examples])
    return model


def current_model():
    """The trained model, retrained whenever the number of officer corrections changes.
    On serverless hosts many copies of the app run at once; this keeps every copy in step
    with corrections made through any of them (training takes well under a second)."""
    global MODEL, MODEL_CORRECTIONS
    with connect() as db:
        corrections = db.execute("SELECT COUNT(*) AS n FROM corrections").fetchone()["n"]
    if MODEL is None or corrections != MODEL_CORRECTIONS:
        MODEL, MODEL_CORRECTIONS = train_classifier(), corrections
    return MODEL


def evaluate_model():
    """Honest accuracy: 5-fold cross-validation (train on 80%, test on the unseen 20%, 5 times)."""
    examples = all_training_examples()
    sentences = [s for s, _ in examples]
    labels = [label for _, label in examples]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_val_score(build_model(), sentences, labels, cv=folds)
    predictions = cross_val_predict(build_model(), sentences, labels, cv=folds)

    print(f"Training examples : {len(examples)}  ({len(examples) - len(TRAINING_DATA)} from officer corrections)")
    print(f"Per-fold accuracy : {', '.join(f'{s:.0%}' for s in scores)}")
    print(f"Average accuracy  : {scores.mean():.1%}\n")
    print(classification_report(labels, predictions, digits=2))
    print("Confusion matrix (rows = true, columns = predicted):")
    names = sorted(set(labels))
    print("              " + " ".join(f"{n[:6]:>7}" for n in names))
    for name, row in zip(names, confusion_matrix(labels, predictions, labels=names)):
        print(f"{name:>12}  " + " ".join(f"{v:>7}" for v in row))


# ===========================================================================
# 4. DATABASE  (SQLite - a single file, no setup needed)
# ===========================================================================

class PostgresDB:
    """Lets the rest of the code use SQLite-style '?' placeholders on Postgres too."""

    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=()):
        return self.conn.execute(sql.replace("?", "%s"), params)


@contextmanager
def connect():
    """Open the database, save changes when done, and always close it."""
    if USE_POSTGRES:
        import psycopg                      # only needed when a hosted database is configured
        from psycopg.rows import dict_row
        # prepare_threshold=None: works through connection poolers (Neon, Supabase, PgBouncer)
        conn = psycopg.connect(DATABASE_URL, row_factory=dict_row, prepare_threshold=None, connect_timeout=10)
        db = PostgresDB(conn)
    else:
        conn = db = sqlite3.connect(DATABASE_FILE, timeout=10)
        conn.row_factory = sqlite3.Row  # lets us use row["column"] instead of row[0]
    try:
        yield db
        conn.commit()
    finally:
        conn.close()


def setup_database():
    id_column = "id SERIAL PRIMARY KEY" if USE_POSTGRES else "id INTEGER PRIMARY KEY AUTOINCREMENT"
    for attempt in range(2):  # two serverless copies starting at once can race on CREATE TABLE
        try:
            with connect() as db:
                db.execute(f"""CREATE TABLE IF NOT EXISTS complaints (
                    {id_column},
                    created_at TEXT, updated_at TEXT, name TEXT, phone TEXT, text TEXT,
                    department TEXT, confidence REAL, runner_up TEXT,
                    urgency TEXT, reasons TEXT, location TEXT, spelling TEXT,
                    status TEXT, remark TEXT)""")
                db.execute("CREATE TABLE IF NOT EXISTS corrections (text TEXT, department TEXT)")
            return
        except Exception:
            if attempt:
                raise


def now():
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M")


def save_complaint(name, phone, text, result):
    sql = """INSERT INTO complaints (created_at, updated_at, name, phone, text, department,
             confidence, runner_up, urgency, reasons, location, spelling, status, remark)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Open', '')"""
    params = (now(), now(), name, phone, text, str(result["department"]), result["confidence"],
              str(result["runner_up"]), result["urgency"], result["reasons"], result["location"],
              result["spelling"])
    with connect() as db:
        if USE_POSTGRES:
            return db.execute(sql + " RETURNING id", params).fetchone()["id"]
        return db.execute(sql, params).lastrowid


def get_complaint(complaint_id):
    with connect() as db:
        row = db.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
    return dict(row) if row else None


def find_complaints(department="", status=""):
    """Government view: unresolved first, then most urgent, then newest."""
    sql = "SELECT * FROM complaints WHERE 1=1"
    params = []
    if department:
        sql += " AND department = ?"
        params.append(department)
    if status:
        sql += " AND status = ?"
        params.append(status)
    sql += """ ORDER BY status = 'Resolved',
               CASE urgency WHEN 'HIGH' THEN 0 WHEN 'MEDIUM' THEN 1 ELSE 2 END,
               id DESC"""
    with connect() as db:
        return [dict(row) for row in db.execute(sql, params)]


def similar_open_complaints(complaint):
    """Other unresolved complaints in the same department that say nearly the same thing."""
    others = [(c["id"], c["text"]) for c in find_complaints(complaint["department"])
              if c["id"] != complaint["id"] and c["status"] != "Resolved"]
    return find_similar(complaint["text"], others)


def update_complaint(complaint_id, status, remark):
    with connect() as db:
        db.execute("UPDATE complaints SET status = ?, remark = ?, updated_at = ? WHERE id = ?",
                   (status, remark, now(), complaint_id))


def reassign_department(complaint_id, department):
    """Officer says the model was wrong: fix this complaint AND remember it for training."""
    complaint = get_complaint(complaint_id)
    with connect() as db:
        db.execute("UPDATE complaints SET department = ?, confidence = 1.0, runner_up = '', updated_at = ? WHERE id = ?",
                   (department, now(), complaint_id))
        db.execute("INSERT INTO corrections VALUES (?, ?)", (complaint["text"], department))


def reference_id(complaint_id):
    return f"SHK-{complaint_id:04d}"


def parse_reference(ref):
    """'SHK-0007', 'shk7' or '7'  ->  7"""
    digits = re.sub(r"\D", "", ref or "")
    return int(digits) if digits and len(digits) <= 9 else None


# ===========================================================================
# 5. WEB PAGES  (two sides: Citizen and Government)
# ===========================================================================

STYLE = """
* { box-sizing: border-box; }
body { margin: 0; font: 15px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       color: #111; background: #fff; }
main { max-width: 680px; margin: 0 auto; padding: 32px 20px 80px; }
main.wide { max-width: 1000px; }
header { display: flex; justify-content: space-between; align-items: center;
         max-width: 1000px; margin: 0 auto; padding: 20px; border-bottom: 1px solid #eee; }
header .brand { font-weight: 700; letter-spacing: -.02em; color: #111; text-decoration: none; }
header nav a { margin-left: 20px; color: #666; text-decoration: none; font-size: 14px; }
header nav a:hover { color: #111; }
h1 { font-size: 28px; letter-spacing: -.02em; margin: 24px 0 8px; }
h2 { font-size: 16px; margin: 32px 0 12px; }
.muted { color: #777; } .small { font-size: 13px; }
a { color: #111; }
label { display: block; font-size: 13px; color: #555; margin: 16px 0 6px; }
input, textarea, select { width: 100%; padding: 10px 12px; border: 1px solid #ddd; border-radius: 8px;
         font: inherit; background: #fff; }
input:focus, textarea:focus, select:focus { outline: none; border-color: #111; }
.btn { display: inline-block; padding: 10px 18px; border-radius: 8px; border: 1px solid #111;
       background: #111; color: #fff; font: inherit; font-size: 14px; cursor: pointer; text-decoration: none; }
.btn.ghost { background: #fff; color: #111; border-color: #ddd; }
.btn.ghost:hover { border-color: #111; }
.row { display: flex; gap: 8px; flex-wrap: wrap; align-items: end; }
.row > * { flex: 1; } .row > .btn { flex: 0; white-space: nowrap; }
.box { border: 1px solid #eee; border-radius: 12px; padding: 20px; margin: 16px 0; }
.choices { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 32px; }
.choice { border: 1px solid #eee; border-radius: 12px; padding: 28px; text-decoration: none; color: #111; }
.choice:hover { border-color: #111; }
.choice b { display: block; font-size: 18px; margin-bottom: 6px; }
dl { display: grid; grid-template-columns: 120px 1fr; gap: 8px 16px; margin: 0; }
dt { color: #777; font-size: 14px; } dd { margin: 0; }
.pill { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; padding: 2px 10px;
        border-radius: 99px; background: #f4f4f4; white-space: nowrap; }
.pill::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: #999; }
.pill.HIGH::before { background: #dc2626; } .pill.MEDIUM::before { background: #f59e0b; }
.pill.LOW::before, .pill.Resolved::before { background: #16a34a; }
.pill.Open::before { background: #999; } .pill.In.Progress::before { background: #2563eb; }
.alert { border-left: 3px solid #dc2626; padding: 8px 14px; background: #fef2f2; margin: 16px 0; }
.reply { border-left: 3px solid #111; padding: 8px 14px; background: #fafafa; margin: 16px 0; }
pre { white-space: pre-wrap; font: 14px/1.6 ui-monospace, Menlo, monospace; background: #fafafa;
      border: 1px solid #eee; border-radius: 8px; padding: 16px; margin: 0 0 12px; }
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 24px 0; }
.stat { border: 1px solid #eee; border-radius: 12px; padding: 16px; }
.stat b { display: block; font-size: 26px; letter-spacing: -.02em; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th { text-align: left; font-weight: 500; color: #777; font-size: 12px; text-transform: uppercase;
     letter-spacing: .04em; padding: 10px 8px; border-bottom: 1px solid #eee; }
td { padding: 12px 8px; border-bottom: 1px solid #f2f2f2; vertical-align: top; }
tr.link:hover { background: #fafafa; cursor: pointer; }
.error { color: #dc2626; font-size: 14px; }
.tokens { display: flex; flex-wrap: wrap; gap: 4px; }
.tokens span { font: 12px ui-monospace, Menlo, monospace; background: #f4f4f4; padding: 2px 6px; border-radius: 4px; }
.tokens span.fix { background: #fef3c7; }
details summary { cursor: pointer; font-weight: 600; margin: 32px 0 12px; }
.trend { display: flex; gap: 8px; flex-wrap: wrap; margin: 8px 0 24px; }
@media (max-width: 640px) { .choices, .stats { grid-template-columns: 1fr 1fr; } dl { grid-template-columns: 1fr; } }
"""

e = html.escape  # short name: makes any user text safe to show inside HTML


def page(title, body, side="citizen", wide=False):
    if side == "gov":
        links = '<a href="/gov">Complaints</a><a href="/gov/logout">Log out</a>'
    else:
        links = '<a href="/citizen">Report</a><a href="/citizen/track">Track</a><a href="/gov">Government</a>'
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Shikayat</title><style>{STYLE}</style></head><body>
<header><a class="brand" href="/">Shikayat{' · Government' if side == 'gov' else ''}</a><nav>{links}</nav></header>
<main class="{'wide' if wide else ''}">{body}</main></body></html>"""


def pill(value):
    return f'<span class="pill {e(value)}">{e(value)}</span>'


# ---------------- Landing ----------------

def landing_page():
    return page("Home", """
<h1>Report civic problems.<br>Get them fixed.</h1>
<p class="muted">Describe a problem in your own words. Shikayat finds the right department,
judges how urgent it is, and writes the formal complaint for you.</p>
<div class="choices">
  <a class="choice" href="/citizen"><b>I'm a citizen →</b>
    <span class="muted">Report a problem or track your complaint</span></a>
  <a class="choice" href="/gov"><b>I'm an officer →</b>
    <span class="muted">View, prioritise and resolve complaints</span></a>
</div>""")


# ---------------- Citizen side ----------------

def citizen_report_page():
    return page("Report", """
<h1>Report a problem</h1>
<p class="muted">Mention where it is and how long it's been happening.</p>
<form method="post" action="/citizen/submit">
  <label>What's the problem?</label>
  <textarea name="text" rows="5" required
    placeholder="Streetlight near Byrasandra Bus Stop has been off for 3 days, very dark at night"></textarea>
  <div class="row">
    <div><label>Name (optional)</label><input name="name"></div>
    <div><label>Phone (optional)</label><input name="phone"></div>
  </div>
  <p><button class="btn">Submit complaint</button></p>
</form>""")


def citizen_complaint_page(c):
    dept = DEPARTMENTS[c["department"]]
    letter = write_formal_letter(c)
    subject = quote(f"Complaint {reference_id(c['id'])}: civic issue at {c['location']}")

    alert = ""
    if c["urgency"] == "HIGH" and c["status"] != "Resolved":
        alert = f'<div class="alert">This looks dangerous. Call <a href="tel:{dept["helpline"]}"><b>{dept["helpline"]}</b></a> now.</div>'
    notes = ""
    if c["spelling"]:
        notes += f'<p class="small muted">We understood a few words as: {e(c["spelling"])}</p>'
    similar = similar_open_complaints(c)
    if similar:
        refs = ", ".join(reference_id(cid) for cid, _ in similar[:3])
        notes += f'<p class="small muted">Similar complaints already reported: {refs}. Yours has been added too, which helps raise priority.</p>'

    reply = ""
    if c["remark"]:
        reply = f'<div class="reply"><span class="small muted">Response from {e(dept["name"])}</span><br>{e(c["remark"])}</div>'

    return page(reference_id(c["id"]), f"""
<p class="small muted">Your reference number. Save it to track this complaint.</p>
<h1>{reference_id(c['id'])}</h1>
{alert}
<div class="box"><dl>
  <dt>Status</dt><dd>{pill(c['status'])} <span class="small muted">updated {e(c['updated_at'])}</span></dd>
  <dt>Department</dt><dd>{e(dept['name'])}</dd>
  <dt>Helpline</dt><dd><a href="tel:{dept['helpline']}">{dept['helpline']}</a></dd>
  <dt>Urgency</dt><dd>{pill(c['urgency'])}</dd>
  <dt>Location</dt><dd>{e(c['location'])}</dd>
</dl></div>
{notes}
{reply}
<h2>Your formal complaint</h2>
<pre id="letter">{e(letter)}</pre>
<div class="row" style="justify-content:start">
  <a class="btn" href="mailto:?subject={subject}&body={quote(letter)}">Email</a>
  <a class="btn ghost" href="https://wa.me/?text={quote(letter)}" target="_blank">WhatsApp</a>
  <a class="btn ghost" href="/download?id={c['id']}">Download</a>
  <button class="btn ghost" onclick="navigator.clipboard.writeText(document.getElementById('letter').innerText);
    this.innerText='Copied'">Copy</button>
</div>""")


def citizen_track_page(message=""):
    error = f'<p class="error">{e(message)}</p>' if message else ""
    return page("Track", f"""
<h1>Track a complaint</h1>
<p class="muted">Enter the reference number you got when you reported it.</p>
<form method="get" action="/citizen/track" class="row">
  <input name="ref" placeholder="SHK-0001" required>
  <button class="btn">Track</button>
</form>{error}""")


# ---------------- Government side ----------------

def gov_login_page(message=""):
    error = f'<p class="error">{e(message)}</p>' if message else ""
    return page("Officer login", f"""
<h1>Officer login</h1>
<p class="muted">Government staff only.</p>
<form method="post" action="/gov/login" class="row">
  <input type="password" name="password" placeholder="Password" required autofocus>
  <button class="btn">Log in</button>
</form>{error}""")


def gov_dashboard_page(department, status, query):
    complaints = find_complaints(department, status)
    if query:
        complaints = search_complaints(query, complaints)
    everything = find_complaints()
    unresolved = [c for c in everything if c["status"] != "Resolved"]

    stats = [
        ("Total", len(everything)),
        ("Unresolved", len(unresolved)),
        ("High urgency open", sum(c["urgency"] == "HIGH" for c in unresolved)),
        ("Resolved", len(everything) - len(unresolved)),
    ]
    stat_boxes = "".join(f'<div class="stat"><b>{n}</b><span class="small muted">{label}</span></div>'
                         for label, n in stats)

    trends = trending_issues([c["text"] for c in unresolved])
    trend_html = ""
    if trends:
        trend_html = ('<p class="small muted" style="margin-bottom:0">Trending in open complaints</p><div class="trend">'
                      + "".join(f'<a class="pill" href="/gov?q={quote(p)}">{e(p)} · {n}</a>' for p, n in trends)
                      + "</div>")

    dept_options = '<option value="">All departments</option>' + "".join(
        f'<option value="{k}" {"selected" if k == department else ""}>{d["name"]}</option>'
        for k, d in DEPARTMENTS.items())
    status_options = '<option value="">All statuses</option>' + "".join(
        f'<option {"selected" if s == status else ""}>{s}</option>' for s in STATUSES)

    rows = "".join(f"""
<tr class="link" onclick="location='/gov/complaint?id={c['id']}'">
  <td><a href="/gov/complaint?id={c['id']}">{reference_id(c['id'])}</a><br>
      <span class="small muted">{e(c['created_at'])}</span></td>
  <td>{e(c['text'][:90])}{'…' if len(c['text']) > 90 else ''}<br>
      <span class="small muted">{e(c['location'])}</span></td>
  <td>{e(DEPARTMENTS[c['department']]['name'])}</td>
  <td>{pill(c['urgency'])}</td>
  <td>{pill(c['status'])}</td>
</tr>""" for c in complaints)

    storage_warning = ""
    if ON_VERCEL and not USE_POSTGRES:
        storage_warning = ('<div class="alert">Temporary storage: complaints may reset between visits. '
                           'Connect a Postgres database (set DATABASE_URL) to keep them permanently.</div>')

    return page("Complaints", f"""
<h1>Complaints</h1>
{storage_warning}
<p class="muted">{'Search results, best match first.' if query else 'Sorted by priority: unresolved first, then most urgent.'}</p>
<div class="stats">{stat_boxes}</div>
{trend_html}
<form method="get" action="/gov" class="row">
  <input name="q" value="{e(query)}" placeholder="Search complaints, e.g. flooded drain">
  <select name="department">{dept_options}</select>
  <select name="status">{status_options}</select>
  <button class="btn ghost">Filter</button>
</form>
<table>
  <tr><th>Ref</th><th>Complaint</th><th>Department</th><th>Urgency</th><th>Status</th></tr>
  {rows or '<tr><td colspan="5" class="muted">No complaints found.</td></tr>'}
</table>""", side="gov", wide=True)


def gov_complaint_page(c):
    dept = DEPARTMENTS[c["department"]]
    unsure = ""
    if c["runner_up"]:
        unsure = f' <span class="small muted">· close call, could be {e(DEPARTMENTS[c["runner_up"]]["name"])}</span>'

    similar = similar_open_complaints(c)
    duplicates = ""
    if similar:
        links = "".join(f'<li><a href="/gov/complaint?id={cid}">{reference_id(cid)}</a> '
                        f'<span class="small muted">{score:.0%} similar</span></li>' for cid, score in similar[:5])
        duplicates = f'<div class="reply"><b>Possible duplicates</b> (cosine similarity of TF-IDF vectors)<ul>{links}</ul></div>'

    steps = preprocess(c["text"])
    fixed = {right for _, right in steps["fixes"]}
    def chips(words):
        return '<div class="tokens">' + "".join(
            f'<span class="{"fix" if w in fixed else ""}">{e(w)}</span>' for w in words) + "</div>"
    breakdown = f"""
<details><summary>How the NLP pipeline read this complaint</summary>
<dl>
  <dt>1. Tokens</dt><dd>{chips(steps['tokens'])}</dd>
  <dt>2. Spelling</dt><dd>{e(', '.join(f'{a} → {b}' for a, b in steps['fixes'])) or '<span class="muted">no errors found</span>'}</dd>
  <dt>3. Stop words removed</dt><dd>{chips(steps['content'])}</dd>
  <dt>4. Stems</dt><dd>{chips(steps['stems'])}</dd>
  <dt>5. Bigrams</dt><dd>{chips(ngrams(steps['stems'], 2))}</dd>
  <dt>6. Naive Bayes</dt><dd>{e(dept['name'])} · p = {c['confidence']:.2f}</dd>
  <dt>7. Extracted</dt><dd>location: {e(c['location'])}<br>urgency: {e(c['urgency'])} ({e(c['reasons'] or 'none')})</dd>
</dl></details>"""

    dept_options = "".join(
        f'<option value="{k}" {"selected" if k == c["department"] else ""}>{d["name"]}</option>'
        for k, d in DEPARTMENTS.items())
    status_options = "".join(
        f'<option {"selected" if s == c["status"] else ""}>{s}</option>' for s in STATUSES)

    return page(reference_id(c["id"]), f"""
<p class="small"><a href="/gov">← All complaints</a></p>
<h1>{reference_id(c['id'])} {pill(c['urgency'])}</h1>
<p class="muted small">Filed {e(c['created_at'])} · updated {e(c['updated_at'])}</p>

<div class="box"><p style="margin-top:0">“{e(c['text'])}”</p>
<dl>
  <dt>Citizen</dt><dd>{e(c['name'] or 'Anonymous')} {('· ' + e(c['phone'])) if c['phone'] else ''}</dd>
  <dt>Location</dt><dd>{e(c['location'])}</dd>
  <dt>Department</dt><dd>{e(dept['name'])}{unsure}</dd>
  <dt>Urgency</dt><dd>{pill(c['urgency'])} <span class="small muted">{e(c['reasons'] or 'no danger signs')}</span></dd>
  <dt>Status</dt><dd>{pill(c['status'])}</dd>
</dl></div>
{duplicates}

<h2>Update and reply to citizen</h2>
<form method="post" action="/gov/update">
  <input type="hidden" name="id" value="{c['id']}">
  <label>Status</label><select name="status">{status_options}</select>
  <label>Message to citizen (shown on their tracking page)</label>
  <textarea name="remark" rows="3" placeholder="Team assigned, will be fixed by Monday.">{e(c['remark'])}</textarea>
  <p><button class="btn">Save update</button></p>
</form>

<h2>Wrong department?</h2>
<p class="small muted">Reassigning also teaches the NLP model, so similar complaints are routed correctly next time.</p>
<form method="post" action="/gov/reassign" class="row">
  <input type="hidden" name="id" value="{c['id']}">
  <select name="department">{dept_options}</select>
  <button class="btn ghost">Reassign</button>
</form>
{breakdown}""", side="gov", wide=True)


# ===========================================================================
# 6. WEB SERVER  (Python's built-in server - no Flask needed)
# ===========================================================================

MODEL = None             # trained on first use, retrained whenever an officer reassigns a complaint
MODEL_CORRECTIONS = -1   # how many corrections MODEL was trained with


def officer_token():
    """Login cookie value. Derived from the password, so it works on every server instance
    (Vercel runs many short-lived copies of the app that share no memory)."""
    return hashlib.sha256(f"shikayat-officer:{GOV_PASSWORD}".encode()).hexdigest()


class ShikayatServer(BaseHTTPRequestHandler):

    # ---- GET: show pages ------------------------------------------------
    def do_GET(self):
        url = urlparse(self.path)
        path = url.path.rstrip("/") or "/"
        query = {key: values[0] for key, values in parse_qs(url.query).items()}

        # landing + citizen side (open to everyone)
        if path == "/":
            return self.send_html(landing_page())
        if path == "/citizen":
            return self.send_html(citizen_report_page())
        if path == "/citizen/complaint":
            c = get_complaint(parse_reference(query.get("id")))
            return self.send_html(citizen_complaint_page(c) if c else citizen_track_page("Complaint not found."))
        if path == "/citizen/track":
            if "ref" not in query:
                return self.send_html(citizen_track_page())
            if get_complaint(parse_reference(query["ref"])):
                return self.redirect(f"/citizen/complaint?id={parse_reference(query['ref'])}")
            return self.send_html(citizen_track_page(f"No complaint found for {query['ref']}."))
        if path == "/download":
            c = get_complaint(parse_reference(query.get("id")))
            if c:
                return self.send_file(write_formal_letter(c), f"{reference_id(c['id'])}.txt")
            return self.send_html(citizen_track_page("Complaint not found."))

        # government side (login required)
        if path == "/gov/logout":
            return self.redirect("/", cookie="session=; Max-Age=0; Path=/")
        if path.startswith("/gov") and not self.is_officer():
            return self.send_html(gov_login_page())
        if path == "/gov":
            return self.send_html(gov_dashboard_page(query.get("department", ""), query.get("status", ""), query.get("q", "")))
        if path == "/gov/complaint":
            c = get_complaint(parse_reference(query.get("id")))
            return self.send_html(gov_complaint_page(c)) if c else self.redirect("/gov")

        self.send_html(page("Not found", "<h1>Page not found</h1>"), status=404)

    # ---- POST: forms that change data ------------------------------------
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        form = {key: values[0] for key, values in parse_qs(self.rfile.read(length).decode()).items()}
        path = urlparse(self.path).path.rstrip("/") or "/"

        if path == "/citizen/submit" and form.get("text", "").strip():
            text = form["text"].strip()[:2000]
            result = analyse(current_model(), text)
            new_id = save_complaint(form.get("name", "").strip()[:100], form.get("phone", "").strip()[:20], text, result)
            return self.redirect(f"/citizen/complaint?id={new_id}")

        if path == "/gov/login":
            if secrets.compare_digest(form.get("password", "").encode(), GOV_PASSWORD.encode()):
                secure = "; Secure" if ON_HTTPS_HOST else ""
                return self.redirect("/gov", cookie=f"session={officer_token()}; HttpOnly; Path=/; SameSite=Lax{secure}")
            return self.send_html(gov_login_page("Wrong password."))

        if path.startswith("/gov") and not self.is_officer():
            return self.redirect("/gov")

        complaint_id = parse_reference(form.get("id"))
        if complaint_id is None or not get_complaint(complaint_id):
            return self.redirect("/gov" if path.startswith("/gov") else "/")

        if path == "/gov/update" and form.get("status") in STATUSES:
            update_complaint(complaint_id, form["status"], form.get("remark", "").strip()[:2000])
            return self.redirect(f"/gov/complaint?id={complaint_id}")

        if path == "/gov/reassign" and form.get("department") in DEPARTMENTS:
            reassign_department(complaint_id, form["department"])
            current_model()  # the model learns from this correction immediately
            return self.redirect(f"/gov/complaint?id={complaint_id}")

        self.redirect("/")

    # ---- login helpers ---------------------------------------------------
    def session_token(self):
        cookies = SimpleCookie(self.headers.get("Cookie", ""))
        return cookies["session"].value if "session" in cookies else None

    def is_officer(self):
        token = self.session_token()
        return token is not None and secrets.compare_digest(token, officer_token())

    # ---- response helpers ------------------------------------------------
    def send_security_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")  # pages show live complaint data

    def send_html(self, content, status=200):
        body = content.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, text, filename):
        body = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(body)))
        self.send_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def redirect(self, location, cookie=None):
        self.send_response(303)  # "See Other": go to this page after a form submit
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()

    def log_message(self, *args):
        pass  # keep the terminal quiet


class WSGIRequest(ShikayatServer):
    """Runs the same request handler without a socket, so the app also works on WSGI hosts
    (Vercel, gunicorn, ...). Only the input and output plumbing is replaced."""

    def __init__(self, environ):
        query = environ.get("QUERY_STRING", "")
        self.path = (environ.get("PATH_INFO") or "/") + (f"?{query}" if query else "")
        self.headers = {"Cookie": environ.get("HTTP_COOKIE", ""),
                        "Content-Length": environ.get("CONTENT_LENGTH") or "0"}
        self.rfile = environ["wsgi.input"]
        self.wfile = io.BytesIO()
        self.status, self.response_headers = 200, []

    def send_response(self, code, message=None):
        self.status = code

    def send_header(self, keyword, value):
        self.response_headers.append((keyword, str(value)))

    def end_headers(self):
        pass


DATABASE_READY = False


def app(environ, start_response):
    """Standard WSGI entry point. Vercel loads it from app.py; `gunicorn app:app` also works."""
    global DATABASE_READY
    request = WSGIRequest(environ)
    method = environ.get("REQUEST_METHOD", "GET").upper()
    try:
        if not DATABASE_READY:
            setup_database()
            DATABASE_READY = True
        if method == "POST":
            request.do_POST()
        elif method in ("GET", "HEAD"):
            request.do_GET()
        else:
            request.send_html(page("Not allowed", "<h1>Method not allowed</h1>"), status=405)
    except Exception:
        traceback.print_exc()  # shows up in the host's runtime logs
        request = WSGIRequest(environ)
        request.send_html(page("Error", "<h1>Something went wrong</h1>"
                               "<p class='muted'>Please try again in a moment.</p>"), status=500)
    body = b"" if method == "HEAD" else request.wfile.getvalue()
    start_response(f"{request.status} {HTTPStatus(request.status).phrase}", request.response_headers)
    return [body]


# ===========================================================================
# 7. ENTRY POINT
# ===========================================================================

DEMO_COMPLAINTS = [
    "The transformer near Byrasandra Bus Stop has been sparking since last night, kids play there!!",
    "garbage not picked up for 2 weeks in Jayanagar 4th Block 560041, it stinks so bad",
    "no water for three days at Koramangala 5th Block",
    "the streetlight opposite BNMIT College is off and the road is totally dark",
    "huge pothole on Outer Ring Road, two bikes already had an accident",
    "the drainge is overflowng near Shanti Nagar and tap water is dirty",
]


def run_demo(model):
    """Terminal demo: analyse sample complaints without saving them."""
    for text in DEMO_COMPLAINTS:
        r = analyse(model, text)
        steps = preprocess(text)
        print(f"\nCOMPLAINT  : {text}")
        print(f"Stems      : {steps['stems']}")
        if r["spelling"]:
            print(f"Spelling   : {r['spelling']}")
        print(f"Department : {DEPARTMENTS[r['department']]['name']}  (p = {r['confidence']:.2f})")
        print(f"Urgency    : {r['urgency']}  ({r['reasons'] or 'no danger signs'})")
        print(f"Location   : {r['location']}")


def main():
    global MODEL
    setup_database()

    if "--evaluate" in sys.argv:
        evaluate_model()
        return

    MODEL = train_classifier()

    if "--demo" in sys.argv:
        run_demo(MODEL)
        return

    host = "0.0.0.0" if RUNNING_IN_CLOUD else "localhost"  # 0.0.0.0 = reachable from the internet
    server = ThreadingHTTPServer((host, PORT), ShikayatServer)  # handles many users at once
    print(f"Shikayat is running on port {PORT}  (press Ctrl+C to stop)")
    print(f"Government portal password: {'(set via GOV_PASSWORD)' if 'GOV_PASSWORD' in os.environ else GOV_PASSWORD}")
    if not RUNNING_IN_CLOUD:
        webbrowser.open(f"http://localhost:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
