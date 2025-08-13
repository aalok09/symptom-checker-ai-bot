from flask import Flask, request, jsonify
from flask_cors import CORS
from infer_pipeline import RAGPipeline, build_or_load_vs

SMALL_TALK = {
    "hello": "Hello! I can help with questions about abdominal pain in adults.",
    "hi": "Hi! Tell me your question related to abdominal pain in adults.",
    "how are you": "Doing great! How can I assist with abdominal pain information today?"
}

app = Flask(__name__)
CORS(app)

build_or_load_vs()
pipe = RAGPipeline()

@app.route("/chat", methods=["POST"])
def chat():
    msg = (request.json or {}).get("message","").strip()
    key = msg.lower()
    if key in SMALL_TALK:
        return jsonify({"reply": SMALL_TALK[key]})
    reply = pipe.answer(msg)
    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
