# Shikayat: an NLP Civic Complaint System

**Live demo:** https://YOUR-APP-NAME.onrender.com  *(replace after deploying, see [Deployment](#8-deployment))*
**Officer portal password (demo):** set by you on Render · `officer123` when run locally

Mini project for **Natural Language Processing (24CSE154)**, Dept. of CSE, B.N.M. Institute of Technology.

Shikayat has two sides:

- **Citizens** describe a civic problem (pothole, garbage, power cut, water supply, streetlight,
  traffic) in their own words, spelling mistakes included. They get the right department, an
  urgency rating, a formal complaint letter and a reference number to track it.
- **Government officers** log in to see every complaint sorted by urgency. They can search, spot
  duplicates and trending issues, update the status, reply to the citizen, and correct the
  model when it picks the wrong department.

Every NLP technique used comes from the course syllabus (see [section 4](#4-syllabus-mapping)).

---

## 1. Problem statement

Citizens don't report civic issues because they don't know **which department** is responsible,
**how to write** a formal complaint, or **whether it's urgent**, and they never hear back.
Departments get messy, misspelled, duplicate complaints with no prioritisation.

## 2. Features

| Citizen side | Government side |
|---|---|
| Report in plain language, typos are fine | Password-protected officer portal |
| Automatic department + helpline | Complaints sorted by urgency (unresolved first) |
| Urgency rating with reasons, "call now" warning if dangerous | Stats: total, unresolved, high-urgency, resolved |
| Location and PIN code extracted | **Search engine** over complaints (stemming + ranking) |
| Formal complaint letter: Email / WhatsApp / Download / Copy | **Trending issues** from bigram counts |
| Reference number (`SHK-0007`) to track status | **Duplicate detection** by cosine similarity |
| Sees the officer's reply on the tracking page | Update status + reply to citizen |
| Told if the same issue was already reported | Reassign department → **model retrains instantly** |
| | Step-by-step view of how the NLP pipeline read each complaint |

## 3. NLP pipeline

```
Complaint text
  │
  ├─ 1. Tokenization (regex)                       "Garbge not colected!!" → [garbge, not, colected]
  ├─ 2. Spelling correction (min. edit distance)   garbge → garbage, colected → collected
  ├─ 3. Stop-word removal                          [garbage, collected]
  ├─ 4. Stemming (Porter)                          [garbag, collect]
  ├─ 5. N-grams (unigrams + bigrams)               [garbag, collect, garbag collect]
  ├─ 6. TF-IDF vectorisation
  ├─ 7. Multinomial Naive Bayes (Laplace smoothing) → department + probability
  └─ 8. Information extraction (regex)             location, PIN code, duration, urgency
         │
         ├─ Formal letter (template)
         ├─ Duplicate detection: cosine similarity of TF-IDF vectors
         ├─ Search: inverted index → Boolean match → vector-space ranking
         └─ Trending issues: bigram frequency across open complaints
```

## 4. Syllabus mapping

| Syllabus (24CSE154) | Where it is used | Function in `shikayat.py` |
|---|---|---|
| **M1** Regular expressions | Tokenizing; extracting location, PIN, duration | `tokenize`, `extract_location`, `find_duration_in_days` |
| **M1** Tokenization & stop-word removal *(Practical 1)* | Preprocessing every complaint | `tokenize`, `remove_stop_words` |
| **M1** Stemming *(Practical 2)*, morphological parsing | Grouping word forms (flooding/flooded → flood) | `stem` |
| **M1** Spelling error detection & correction | Fixing citizens' typos before classification | `edit_distance`, `correct_spelling` |
| **M1** Corpus *(Practical 3)* | Labelled complaint corpus + vocabulary for spell-check | `TRAINING_DATA`, `build_vocabulary` |
| **M2** N-grams *(Practical 1)* | Bigram features; trending issues | `ngrams`, `features`, `trending_issues` |
| **M2** Smoothing: Laplace / add-one *(Practical 2)* | `MultinomialNB(alpha=1.0)` | `build_model` |
| **M3** TF-IDF vectorisation *(Practical 2)* | Classifier features, similarity, search ranking | `build_model`, `find_similar` |
| **M3** Text classification *(Practical 1)*, Bayesian classification | Routing to the right department | `build_model`, `classify_department` |
| **M3** Cosine similarity / vector similarity *(Practical 3)* | Duplicate complaint detection | `find_similar`, `similar_open_complaints` |
| **M4** Information extraction *(Practical 1)* | Location, PIN, duration, urgency from free text | `extract_location`, `detect_urgency` |
| **M4** IR system with indexing, stop-word removal, stemming *(Practical 3)* | Officer search: inverted index, Boolean + vector-space model | `search_complaints` |

## 5. Results

5-fold stratified cross-validation on the 84-sentence corpus (`python shikayat.py --evaluate`):

| Metric | Value |
|---|---|
| Per-fold accuracy | 94%, 88%, 71%, 82%, 81% |
| **Average accuracy** | **83.3%** |
| Macro F1-score | 0.84 |

| Department | Precision | Recall | F1 |
|---|---|---|---|
| Electricity | 0.76 | 0.81 | 0.79 |
| Garbage | 0.92 | 0.79 | 0.85 |
| Roads | 0.73 | 0.79 | 0.76 |
| Streetlight | 0.79 | 0.85 | 0.81 |
| Traffic | 1.00 | 0.77 | 0.87 |
| Water | 0.88 | 1.00 | 0.93 |

Logistic Regression scored about the same, but isn't in the syllabus. A word-count
(CountVectorizer) version of Naive Bayes scored 77%, so TF-IDF was kept.

**Tests:** 19 automated tests (`python -m unittest -v`), all passing. They cover each NLP
function, grouped by syllabus module, plus a full end-to-end run through the real web server:
citizen submits → tracks → downloads → officer logs in → searches → replies → reassigns → logs out.

## 6. Screenshots

| | |
|---|---|
| ![Landing](screenshots/1_landing.png) Landing: choose a side | ![Report](screenshots/2_report.png) Citizen: report a problem |
| ![Result](screenshots/3_citizen_result.png) Citizen: result + letter | ![Dashboard](screenshots/4_gov_dashboard.png) Government: dashboard |
| ![Detail](screenshots/5_gov_detail.png) Government: complaint + NLP breakdown | ![Search](screenshots/6_gov_search.png) Government: search |

## 7. Run locally

Needs Python 3.10+.

```bash
git clone https://github.com/YOUR-USERNAME/shikayat.git
cd shikayat
pip install -r requirements.txt
python shikayat.py               # opens http://localhost:8000
```

| Command | What it does |
|---|---|
| `python shikayat.py` | Run the web app (officer password `officer123`) |
| `python shikayat.py --demo` | Show the NLP pipeline on sample complaints in the terminal |
| `python shikayat.py --evaluate` | Accuracy, precision/recall, confusion matrix |
| `python -m unittest -v` | Run all 19 tests |

## 8. Deployment

**Where:** the app can be deployed on **[Render](https://render.com)** (Option A, recommended because data persists for the whole session) or **[Vercel](https://vercel.com)** (Option B).

### Option A: Render

**Why it's deployable as-is:**
- One process, one command: `python shikayat.py`. The web server is Python's built-in `http.server`.
- It reads the `PORT` environment variable that Render provides and listens on `0.0.0.0`.
- Its only dependencies (`scikit-learn`, `nltk`) are in `requirements.txt`. No NLTK data downloads are needed.
- `render.yaml` describes the whole service, so Render can create it in one click.
- The officer password comes from the `GOV_PASSWORD` environment variable, never from the code.

### Steps

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Shikayat: NLP civic complaint system"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/shikayat.git
   git push -u origin main
   ```
2. **Create the service on Render**
   - Sign in to render.com with GitHub → **New +** → **Blueprint** → select the `shikayat` repo.
   - Render reads `render.yaml` and asks for `GOV_PASSWORD`. Type the officer password you want.
   - Click **Apply**. The build takes 2–3 minutes.

   *Manual alternative:* **New +** → **Web Service** → select the repo → Build command
   `pip install -r requirements.txt` → Start command `python shikayat.py` → Instance type **Free** →
   add environment variable `GOV_PASSWORD`.
3. Render gives a URL like `https://shikayat.onrender.com`. Paste it at the top of this README.

Every `git push` to `main` redeploys automatically.

**Free-tier notes:**
- The service sleeps after 15 minutes idle, so the first request takes ~30–50 s. Open it a minute before a demo.
- The disk is temporary: saved complaints (SQLite) reset on restart or redeploy. Fine for a demo; attach a Render disk for permanent data.

### Option B: Vercel

The repo works on **[Vercel](https://vercel.com)** with no changes:
- `app.py` exposes the app as a standard WSGI callable named `app`.
- `vercel.json` builds `app.py` with Vercel's Python runtime and sends every URL to it, whatever
  framework preset the project has.
- `.vercelignore` keeps tests and screenshots out of the deployment bundle.

Steps:
1. Push the repo to GitHub (step 1 above).
2. vercel.com → **Add New… → Project** → import the `shikayat` repo.
3. Project name in lowercase (`shikayat`). Leave the preset, build and output settings as they are.
4. Under **Environment Variables**, add `GOV_PASSWORD` = your officer password.
5. Click **Deploy**. You get a URL like `https://shikayat.vercel.app`.

**Permanent storage (recommended for production):** Vercel runs the app as short-lived serverless
copies, so without a database the complaints live in a temporary SQLite file in `/tmp` and can
disappear between visits (the officer dashboard shows a warning). To keep them:
1. In the Vercel project → **Storage** → **Create Database** → **Neon** (Postgres, free tier) → connect it to the project.
   This adds `DATABASE_URL` to the project's environment variables.
2. **Deployments** → latest deployment → **⋯ → Redeploy**.

The app creates its tables on first use. Any Postgres works: set `DATABASE_URL` (or `POSTGRES_URL`)
to its connection string, on Vercel, Render or locally.

## 9. Project structure

```
shikayat/
├── shikayat.py        # the whole app, in 7 labelled sections:
│                      #   1 knowledge base · 2 NLP pipeline · 3 model training
│                      #   4 database · 5 web pages · 6 web server · 7 entry point
├── test_shikayat.py   # 19 unit + end-to-end tests
├── requirements.txt   # scikit-learn, nltk, psycopg (Postgres)
├── render.yaml        # one-click Render deployment
├── app.py             # WSGI entry point (Vercel, gunicorn)
├── vercel.json        # Vercel routing
├── .vercelignore      # files Vercel doesn't need
├── screenshots/       # UI screenshots used in this README
└── README.md
```

| Layer | Technology |
|---|---|
| NLP | NLTK (Porter stemmer), scikit-learn (TF-IDF, Naive Bayes, cosine similarity), regex |
| Backend | Python `http.server` (built in) |
| Frontend | Server-rendered HTML + CSS, mobile-friendly |
| Database | SQLite (built in), or Postgres when `DATABASE_URL` is set |
| Hosting | Render or Vercel (free tiers) |

## 10. Limitations and future work

- **Small corpus** (84 sentences). Accuracy improves as officers reassign complaints, because every correction becomes training data.
- **English only.** Kannada/Hindi support would reach more citizens.
- **Spell-check vocabulary** is the corpus plus a list of everyday words. Unusual valid words can occasionally be "corrected"; an n-gram language model (Module 2) could choose corrections using context.
- **Module 5 extension:** a pre-trained transformer such as BERT could replace Naive Bayes for better accuracy on unseen phrasing. It was left out to keep the app light enough for the free hosting tier.
- Helplines are Bengaluru defaults. Edit `DEPARTMENTS` for another city.
