# CodeAlpha_FAQChatbot

**CodeAlpha Artificial Intelligence Internship — Task 2: Chatbot for FAQs**

An NLP-powered FAQ Chatbot using **NLTK** preprocessing, **TF-IDF** vectorization, and **Cosine Similarity** matching, served through an interactive Flask chat web interface and CLI.

---

## Features
- **Curated FAQ Knowledge Base (`data/faqs.json`):** 16 structured Q&A entries across internship guidelines, tasks, submission, certification, and technical setup.
- **NLTK Text Preprocessing (`nlp_pipeline.py`):** Regex normalization, tokenization (`word_tokenize`), stopword removal, and `WordNetLemmatizer` lemmatization.
- **TF-IDF + Cosine Similarity Engine (`chatbot_engine.py`):** Unigram + bigram TF-IDF matching with confidence scoring, top-k related topic suggestions, and out-of-scope fallback handling.
- **Interactive Chat UI (`templates/index.html`):** Chat bubbles, clickable quick-question chips, matched FAQ badge, and similarity percentage display.
- **Verified Test Suite:** Automated `pytest` coverage for tokenization, FAQ retrieval accuracy, fallback behavior, and API routes.

---

## Project Structure
```text
CodeAlpha_FAQChatbot/
├── app.py                # Flask server & Chat API (/api/chat, /api/faqs)
├── chatbot_engine.py     # TF-IDF vectorizer & Cosine Similarity matcher
├── nlp_pipeline.py       # NLTK preprocessing (tokenize, stopwords, lemmatize)
├── data/
│   └── faqs.json         # Curated FAQ dataset
├── templates/
│   └── index.html        # Interactive chat web interface
├── cli_demo.py           # Batch CLI demonstration
├── test_chatbot.py       # Automated pytest test suite
├── run.bat               # 1-click Windows launcher (opens http://127.0.0.1:5002)
└── requirements.txt
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Web Application
```bash
python app.py
```
Open **`http://127.0.0.1:5002`** in your browser (or double-click `run.bat` on Windows).

### 3. Run CLI Demo & Tests
```bash
python cli_demo.py
pytest -v
```

---

## Sample Output
```text
User: How many projects must I finish to get my certificate?
Preprocessed tokens: ['many', 'project', 'must', 'finish', 'get', 'certificate']
Matched: True | Confidence: 0.2915 | Category: Completion Criteria
Bot: To be eligible for the CodeAlpha internship certificate, you must complete a minimum of 2 or 3 tasks out of the 4 listed tasks. Submitting only 1 task is considered incomplete.

User: What should I name my GitHub repo?
Preprocessed tokens: ['name', 'github', 'repo']
Matched: True | Confidence: 0.5004 | Category: GitHub Submission
Bot: You should upload your complete source code to a GitHub repository following the naming format CodeAlpha_ProjectName (for example, CodeAlpha_FAQChatbot).
```

---

## Author
- **GitHub:** [@kapadiyapanth123-wq](https://github.com/kapadiyapanth123-wq)
- **Program:** CodeAlpha Artificial Intelligence Internship
