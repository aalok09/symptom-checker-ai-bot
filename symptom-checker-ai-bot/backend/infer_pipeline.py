import json
from pathlib import Path
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from transformers import T5ForConditionalGeneration, T5TokenizerFast
import torch

EMB_NAME = "sentence-transformers/all-MiniLM-L6-v2"
VS_PATH  = "vector_store/abdominal_pain_index"
MODEL_DIR = "models/t5-small-lora"

class RAGPipeline:
    def __init__(self, threshold=0.5):
        self.emb = HuggingFaceEmbeddings(model_name=EMB_NAME)
        self.db = FAISS.load_local(VS_PATH, self.emb, allow_dangerous_deserialization=True)
        self.tokenizer = T5TokenizerFast.from_pretrained(MODEL_DIR)
        self.model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.threshold = threshold

    def _retrieve(self, query, k=3):
        return self.db.similarity_search_with_score(query, k=k)

    def answer(self, query):
        docs = self._retrieve(query, k=3)
        # If nothing close enough, refuse (scores are distances; lower is closer)
        if not docs or all(score > 1.2 for _, score in docs):
            return "I’m not trained for that. Please ask only about abdominal pain in adults."

        context = "\n".join([d.page_content for d, _ in docs])
        prompt = (
            "question: Answer strictly using the provided context about abdominal pain in adults.\n"
            f"Context:\n{context}\n\nUser question: {query}\n"
            "If insufficient info, state you are not trained for that.\n"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        out = self.model.generate(
            **inputs, max_new_tokens=220, num_beams=4, length_penalty=0.9, early_stopping=True
        )
        return self.tokenizer.decode(out[0], skip_special_tokens=True)

def build_or_load_vs():
    vs_dir = Path(VS_PATH)
    if vs_dir.exists():
        return
    raw = Path("data/raw/abdominal_pain_adults.json")
    data = json.loads(raw.read_text(encoding="utf-8"))
    texts = data["blocks"]
    emb = HuggingFaceEmbeddings(model_name=EMB_NAME)
    db = FAISS.from_texts(texts, emb)
    vs_dir.parent.mkdir(parents=True, exist_ok=True)
    db.save_local(VS_PATH)
    print("Vector store built.")
