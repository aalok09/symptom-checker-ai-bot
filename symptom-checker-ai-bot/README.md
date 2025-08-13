# Symptom Checker AI Bot (Abdominal Pain in Adults)

Transformer **fine-tuned (LoRA on T5-small)** + **RAG with FAISS**. Answers **only** from the trained dataset (scraped from Mayo Clinic page for *Abdominal pain in adults*). Off-topic queries are refused.

## Stack
- Backend: Python, Flask, Transformers, PEFT (LoRA), LangChain, FAISS
- Frontend: React + TypeScript (Vite)

## Quickstart

### 1) Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# 1. Scrape Mayo Clinic (requires internet)
python scrape_data.py

# 2. Build supervised Q/A pairs from scraped text
python build_dataset.py

# 3. Fine-tune T5-small with LoRA (CPU OK; GPU faster)
python train_t5_lora.py

# 4. Build vector store and test (optional)
python -c "from infer_pipeline import build_or_load_vs; build_or_load_vs()"

# 5. Run API
python app.py  # http://localhost:5000
```

### 2) Frontend
```bash
cd frontend
npm i
npm run dev  # Vite dev server (e.g., http://localhost:5173)
```

## Usage
- Small talk works: "hello", "hi", "how are you"
- In-scope questions: e.g., "What are common non-serious causes of abdominal pain?"
- Out-of-scope: bot responds, "I’m not trained for that. Please ask only about abdominal pain in adults."

## Notes
- This app is **educational**. It does **not** provide medical diagnosis. For severe/worsening pain or red-flag symptoms, seek urgent care.
- You can adjust refusal strictness in `infer_pipeline.py` by changing the similarity score threshold.
