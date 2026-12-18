"""
AI PDF Chat - chat with your PDF using Groq API
Run:  python app.py   then open http://127.0.0.1:5000
"""
import os
import uuid

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_UPLOAD_MB = 20
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 150
TOP_K = 5              # chunks sent to the model
HISTORY_TURNS = 6      # last N messages remembered

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "change-this-secret-key")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# In-memory store: session id -> document data (resets when server restarts)
DOCS = {}


def sid():
    if "sid" not in session:
        session["sid"] = uuid.uuid4().hex
    return session["sid"]


def extract_pages(file_obj):
    reader = PdfReader(file_obj)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


def make_chunks(pages):
    chunks = []
    for page_no, text in pages:
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"page": page_no, "text": piece})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def build_index(chunks):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return vectorizer, matrix


def retrieve(doc, question):
    q_vec = doc["vectorizer"].transform([question])
    scores = cosine_similarity(q_vec, doc["matrix"]).ravel()
    best = scores.argsort()[::-1][:TOP_K]
    return [doc["chunks"][i] for i in best if scores[i] > 0] or doc["chunks"][:TOP_K]


@app.route("/")
def index():
    sid()
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("pdf")
    if not f or not f.filename.lower().endswith(".pdf"):
        return jsonify(error="Please choose a PDF file."), 400
    try:
        pages = extract_pages(f.stream)
    except Exception:
        return jsonify(error="Could not read this PDF. It may be damaged or password protected."), 400
    if not pages:
        return jsonify(error="No text found. This looks like a scanned PDF (images only)."), 400

    chunks = make_chunks(pages)
    vectorizer, matrix = build_index(chunks)
    DOCS[sid()] = {
        "name": f.filename,
        "chunks": chunks,
        "vectorizer": vectorizer,
        "matrix": matrix,
        "history": [],
    }
    return jsonify(ok=True, name=f.filename, pages=len(pages), chunks=len(chunks))


@app.route("/chat", methods=["POST"])
def chat():
    if client is None:
        return jsonify(error="GROQ_API_KEY is missing. Add it in the .env file and restart."), 500
    doc = DOCS.get(sid())
    if not doc:
        return jsonify(error="Upload a PDF first."), 400

    question = (request.get_json(silent=True) or {}).get("message", "").strip()
    if not question:
        return jsonify(error="Type a question."), 400

    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in retrieve(doc, question))
    system = (
        "You are Arun PDF Assistant. Answer the user's question using ONLY the PDF excerpts "
        "given below. Mention page numbers like (Page 3) when useful. If the answer is not "
        "in the excerpts, say you could not find it in the document. Reply in the same "
        "language the user writes in.\n\nPDF EXCERPTS:\n" + context
    )
    messages = [{"role": "system", "content": system}] + doc["history"][-HISTORY_TURNS:]
    messages.append({"role": "user", "content": question})

    try:
        res = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0.2, max_tokens=1024
        )
        answer = res.choices[0].message.content
    except Exception as e:
        return jsonify(error=f"Groq error: {e}"), 502

    doc["history"] += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    return jsonify(answer=answer)


@app.route("/reset", methods=["POST"])
def reset():
    DOCS.pop(sid(), None)
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(debug=True)
