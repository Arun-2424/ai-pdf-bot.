# Arun PDF Chat

Upload a PDF and ask questions about it. Built with Flask and the Groq API.

## Setup
1. Install Python 3.10 or newer.
2. In this folder run: `pip install -r requirements.txt`
3. Get a free key from https://console.groq.com/keys
4. Copy `.env.example` to `.env` and paste your key as GROQ_API_KEY.
5. Run: `python app.py`
6. Open http://127.0.0.1:5000

## Notes
- Works with text PDFs. Scanned (image-only) PDFs need OCR first.
- Uploaded data is kept in memory and cleared when the server restarts.
- Set a strong SECRET_KEY before putting it online.
