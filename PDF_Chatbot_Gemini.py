"""
PDF RAG Chatbot — Gemini Chat + TF-IDF Retrieval (Improved Version)
pip install pdfplumber google-genai numpy python-dotenv
"""

import os, re, math, time
import pdfplumber
import numpy as np
from collections import Counter
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

CHUNK_SIZE = 1000
TOP_K = 4
API_KEY = os.getenv("GEMINI_API_KEY")

client = None
if API_KEY:
    client = genai.Client(api_key=API_KEY)
else:
    print("⚠️ No API key found. Running in offline mode (no Gemini).")

SYSTEM_PROMPT = """Answer ONLY from the provided PDF context.
If the answer is not in the context, reply: ❌ Not found in the PDF."""


def extract_text(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        return [{"page": i+1, "text": p.extract_text() or ""}
                for i, p in enumerate(pdf.pages) if p.extract_text()]

def make_chunks(pages):
    chunks = []
    for p in pages:
        text = p["text"]
        for i in range(0, len(text), CHUNK_SIZE - 100):
            chunks.append({"page": p["page"], "text": text[i:i+CHUNK_SIZE]})
    return chunks


def tokenize(text):
    return re.findall(r'[a-z]{2,}', text.lower())

def build_index(chunks):
    tfs = [Counter(tokenize(c["text"])) for c in chunks]
    df  = Counter(t for tf in tfs for t in tf)
    N   = len(chunks)

    idf = {t: math.log(N / (v + 1)) for t, v in df.items()}
    vecs = []

    for tf in tfs:
        vec = {t: (f / sum(tf.values())) * idf.get(t, 0) for t, f in tf.items()}
        norm = math.sqrt(sum(v**2 for v in vec.values())) or 1
        vecs.append({t: v / norm for t, v in vec.items()})

    return vecs, idf

def retrieve(query, chunks, vecs, idf):
    qtf = Counter(tokenize(query))
    total = sum(qtf.values()) or 1

    qvec = {t: (f / total) * idf.get(t, 0) for t, f in qtf.items()}
    qnorm = math.sqrt(sum(v**2 for v in qvec.values())) or 1
    qvec = {t: v / qnorm for t, v in qvec.items()}

    scores = [
        sum(qvec.get(t, 0) * vecs[i].get(t, 0) for t in qvec)
        for i in range(len(chunks))
    ]

    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:TOP_K]
    return [chunks[i] for i in top]


def ask_gemini(prompt, history):
    if client is None:
        return None

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-1.5-flash",  
                contents=history,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT
                )
            )
            return response.text

        except Exception as e:
            print(f"⚠️ Attempt {attempt+1} failed: {e}")

            if "429" in str(e):
                print("⏳ Rate limit hit. Waiting 40 seconds...")
                time.sleep(40)
            else:
                break

    return None  

def main():
    pdf_path = input("PDF path: ").strip().strip('"')

    print("⏳ Extracting & indexing…")
    pages = extract_text(pdf_path)
    chunks = make_chunks(pages)
    vecs, idf = build_index(chunks)

    print(f"✅ Indexed {len(chunks)} chunks from {len(pages)} pages.\n")

    history = []

    while True:
        q = input("You: ").strip()
        if not q or q.lower() in ("exit", "quit"):
            break

        top_chunks = retrieve(q, chunks, vecs, idf)

        context = "\n\n".join(
            f"[Page {c['page']}] {c['text']}" for c in top_chunks
        )

        prompt = f"Context:\n{context}\n\nQuestion: {q}"

        history.append(types.Content(role="user", parts=[types.Part(text=prompt)]))


        answer = ask_gemini(prompt, history)

        if answer is None:
            print("\n⚠️ Gemini unavailable. Showing raw PDF results:\n")
            for c in top_chunks:
                print(f"(Page {c['page']}) {c['text'][:300]}...\n")
            continue

        history.append(types.Content(role="model", parts=[types.Part(text=answer)]))

        print(f"\n🤖 {answer}\n")

if __name__ == "__main__":
    main()