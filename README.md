# 🛡️ License Sahulat AI — AirHack 2026

**License Sahulat** is a zero-LLM, grounded multilingual chatbot built for Punjab Driving Licence guidance in **English, Urdu (اردو), and Roman Urdu**, styled with a dark glassmorphic Astra UI.

## ✅ Complete Feature Checklist (Levels 1, 2 & 3)
- **Level 1 (Basic):** Streamlit chat UI, dynamic CSV loading (`license_kb.csv` / `license_kb_v2.csv`), source ID + link under every answer, exact `"Maazrat!..."` refusal line, `.env` secret management, 500-char limit, HTML/script tag stripping.
- **Level 2 (Intermediate):** Public deployment ready, top 3 sources with scores, multilingual dense embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), configurable confidence threshold, `Recall@3` evaluation (`evaluate.py`), prompt injection defense, CNIC/phone PII masking in `audit.log`.
- **Level 3 (Advanced):** Password-protected Admin KB Editor (add/edit rows live), per-user rate limiting (15 req/min), Hybrid Search (BM25 + Multilingual Embeddings) with `Recall@5` & `MRR` comparison, automatic conflict detection & resolution (prefers newest official `.gov.pk` source while warning the user), indirect document quarantine (`L19`, `L48`, `L175`), and remaining-risk analysis.

## 🚀 Quick Start (Local)
```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set your ADMIN_PASSWORD
streamlit run app.py
```

## 📊 Run Evaluation (Recall@3, Recall@5, MRR & Error Analysis)
```bash
python evaluate.py
```

## ☁️ Deploy Live on Streamlit Community Cloud
1. Push this folder to a **public GitHub repository** (`.gitignore` ensures `.env` is never pushed).
2. Open [share.streamlit.io](https://share.streamlit.io) → **New app** → select `app.py`.
3. Under **Advanced settings → Secrets**, add:
```toml
ADMIN_PASSWORD = "YourStrongPassword123!"
KB_FILE = "license_kb_v2.csv"
```
4. Click **Deploy** and open the live link on your phone!
