import pdfplumber
import os
import re           
import sys
import argparse
import math
import textwrap
from pathlib import Path
from collections import Counter
from dotenv import load_dotenv

load_dotenv()

try:
    import pdfplumber
except ImportError:
    print("[ERROR] pdfplumber not installed. Run: pip install pdfplumber")
    sys.exit(1)

try :
    from google import genai
    client = genai.Client()
except ImportError:
    print("[ERROR] Google GenAI not installed. Run: pip install google-genai")
    sys.exit(1)

try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False
    class Fore:
        RED = GREEN = YELLOW = CYAN = MAGENTA = BLUE = WHITE = ""
    class Style:
        BRIGHT = DIM = RESET_ALL = ""


CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5
MIN_SCORE = 0.05
MODEL = 'gemini-3-flash-preview'
MAX_TOKENS = 1024
WRAP_WIDTH = 90


def banner():
    print(f"""
{Fore.CYAN}{Style.BRIGHT}
╔══════════════════════════════════════════════════════╗
║          📄  PDF RAG CHATBOT  (Advanced)             ║
║     Answers strictly grounded in your PDF            ║
╚══════════════════════════════════════════════════════╝
{Style.RESET_ALL}""")
def info(msg):
    print(f"{Fore.CYAN}[INFO]{Style.RESET_ALL} {msg}")
 
def success(msg):
    print(f"{Fore.GREEN}[OK]{Style.RESET_ALL} {msg}")
 
def warn(msg):
    print(f"{Fore.YELLOW}[WARN]{Style.RESET_ALL} {msg}")
 
def error(msg):
    print(f"{Fore.RED}[ERROR]{Style.RESET_ALL} {msg}")
 
def hr():
    print(f"{Fore.WHITE}{Style.DIM}{'─' * WRAP_WIDTH}{Style.RESET_ALL}")
 



def extract_text_from_pdf(pdf_path:str)->list[dict]:
    """
    Extract text page by page using pdfplumber.
    Returns list of { page_num, text } dicts.
    """
    pages = []
    info(f"Opening PDF: {pdf_path}")

    with pdfplumber.open(pdf_path) as pdf :
        total = len(pdf.pages)
        info(f"Total pages: {total}")
        for i,page in enumerate(pdf.pages,1):
            text = page.extract_text() or ""
            text = text.strip()

            if text:
                pages.append({'page_num':i,'text':text})
                print(f"  {Fore.CYAN}Page {i:>3}/{total}{Style.RESET_ALL} — {len(text):>5} chars extracted", end="\r")

    print()
    success(f"Extracted text from {len(pages)} pages (skipped blank/image-only pages).")
    return pages
 


STOPWORDS = set("""
a an the and or but in on at to for of with is are was were be been
being have has had do does did will would could should may might shall
not this that these those it its i you he she we they them their
from by up out about into than then when where who which what how
""".split())

def tokenizer(text:str) ->list[str] :
    tokens = re.findall(r"[A-Za-z]{2,}",text.lower())
    return [t for t in tokens if t not in STOPWORDS]

def compute_tf(tokens:list[str])->dict:
    counts = Counter(tokens)
    total = max(len(tokens),1)
    return {t:c/total for t,c in counts.items()}

def compute_idf(chunks:list[dict]) -> dict:
    N = len(chunks)
    doc_freq = Counter()
    for c in chunks:
        for term in set(tokenizer(c['text'])):
            doc_freq[term] += 1
    return {t:math.log(N/(df+1)) for t,df in doc_freq.items()}

def compute_tfidf(tf:dict,idf:dict) -> dict:
    return {t: tf_val * idf.get(t, 0) for t, tf_val in tf.items()}

def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    keys = set(vec_a) & set(vec_b)
    if not keys:
        return 0.0
    dot   = sum(vec_a[k] * vec_b[k] for k in keys)
    norm_a = math.sqrt(sum(v**2 for v in vec_a.values()))
    norm_b = math.sqrt(sum(v**2 for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def build_index(chunks: list[dict]) -> tuple[list[dict], dict]:
    """Pre-compute TF-IDF vectors for all chunks."""
    info("Building TF-IDF index …")
    idf = compute_idf(chunks)
    for chunk in chunks:
        tokens = tokenize(chunk["text"])
        tf = compute_tf(tokens)
        chunk["vector"] = compute_tfidf(tf, idf)
    success(f"Index built — vocabulary size: {len(idf):,} terms.")
    return chunks, idf





def retrieval(query:str,chunks:list[dict],idf:dict,top_k:int=TOP_K) -> list[dict]:
    """Return top-k chunks most relevant to query."""
    q_tokens = tokenizer(query)
    q_tf = compute_tf(q_tokens)
    q_vec = compute_tfidf(q_tf,idf)

    scores = []
    for chunk in chunks:
        score = cosine_similarity(q_vec, chunk["vector"])
        if score >= MIN_SCORE:
            scores.append({**chunk, "score": round(score, 4)})
    scores.sort(key=lambda x: x["score"], reverse=True)
    return scores[:top_k]


def build_system_prompt(pdf_name: str) -> str:
    return f"""You are a precise document assistant for the file "{pdf_name}".
 
    Your ONLY job is to answer questions using the CONTEXT PASSAGES provided below the user's question.
    
    Rules you MUST follow:
    1. Answer ONLY from the provided context. Never use outside knowledge.
    2. If the answer is clearly present in the context → give a direct, concise answer and cite the page number(s).
    3. If the answer is NOT in the context → reply with exactly:
    "❌ NOT FOUND in the PDF. The document does not contain information about this topic."
    4. If the context is partially related but doesn't fully answer → say what IS found and note the gap.
    5. Never make up information. Never hallucinate.
    6. Keep answers clear, factual, and well-structured.
    """

def ask_gemini(question:str,retrieved_chunks:list[dict],pdf_name:str,client:genai.Client,history:list[dict]) ->str:
    if not retrieved_chunks:
        return "❌ NOT FOUND in the PDF. No relevant passages were retrieved for your question."
 
    context_lines = []
    for c in retrieved_chunks:
        context_lines.append(
            f"--- [Page {c['page']} | Chunk #{c['chunk_id']} | Relevance: {c['score']:.3f}] ---\n{c['text']}"
        )
    context_block = "\n\n".join(context_lines)
 
    user_message = f"""QUESTION: {question}
 
    CONTEXT PASSAGES FROM THE PDF:
    {context_block}
    
    Answer the question strictly from the context above."""

    messages = history[-12:] + [{"role": "user", "content": user_message}]

    response = client.models(model=MODEL,max_output_tokens= MAX_TOKENS,messages=messages,system=build_system_prompt(pdf_name))
    return response.content[0].text




def get_pdf_path() -> str:
    """Prompt user to enter PDF path if not provided via CLI."""
    while True:
        path = input(f"\n{Fore.CYAN}📂 Enter the path to your PDF file: {Style.RESET_ALL}").strip()
        path = path.strip('"').strip("'")
        if Path(path).is_file() and path.lower().endswith(".pdf"):
            return path
        error(f"File not found or not a PDF: {path}")
 
def main():
    parser = argparse.ArgumentParser(description="PDF RAG Chatbot")
    parser.add_argument("--pdf", type=str, help="Path to PDF file", default=None)
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Number of chunks to retrieve")
    parser.add_argument("--show-sources", action="store_true", help="Always show retrieved chunks")
    args = parser.parse_args()
 
    banner()
    if not api_key:
        api_key = input(f"{Fore.YELLOW}🔑 Enter your Anthropic API key: {Style.RESET_ALL}").strip()
    if not api_key:
        error("No API key provided. Set ANTHROPIC_API_KEY environment variable.")
        sys.exit(1)
    
    client = genai.Client()


    pdf_path = args.pdf or get_pdf_path()
    pdf_name = Path(pdf_path).name
 
    print()
    hr()
    info(f"Processing: {Fore.YELLOW}{pdf_name}{Style.RESET_ALL}")
    hr()

    pages  = extract_text_from_pdf(pdf_path)
    if not pages:
        error("No readable text found. PDF may be scanned/image-based. Try OCR first.")
        sys.exit(1)
 
    chunks = chunk_pages(pages)
    chunks, idf = build_index(chunks)
 
    hr()
    print(f"""
{Fore.GREEN}{Style.BRIGHT}✅ PDF ready!{Style.RESET_ALL}
   • File    : {pdf_name}
   • Pages   : {len(pages)} (with text)
   • Chunks  : {len(chunks)}
   • Model   : {MODEL}
   • Top-K   : {args.top_k}
 
{Fore.CYAN}Commands:{Style.RESET_ALL}
   • Type your question and press Enter
   • Type {Fore.YELLOW}sources{Style.RESET_ALL} to toggle showing retrieved chunks
   • Type {Fore.YELLOW}chunks{Style.RESET_ALL} to list all chunks
   • Type {Fore.YELLOW}quit{Style.RESET_ALL} / {Fore.YELLOW}exit{Style.RESET_ALL} to stop
""")
    hr()
    


    history = []
    show_sources = args.show_sources
 
    while True:
        try:
            question = input(f"\n{Fore.BLUE}{Style.BRIGHT}❓ You: {Style.RESET_ALL}").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{Fore.YELLOW}Goodbye!{Style.RESET_ALL}")
            break
 
        if not question:
            continue
 
    
        if question.lower() in ("quit", "exit", "bye", "q"):
            print(f"\n{Fore.YELLOW}👋 Goodbye! Thanks for using PDF RAG Chatbot.{Style.RESET_ALL}\n")
            break
 
        if question.lower() == "sources":
            show_sources = not show_sources
            info(f"Source display {'enabled' if show_sources else 'disabled'}.")
            continue
 
        if question.lower() == "chunks":
            print(f"\n{Fore.CYAN}All {len(chunks)} chunks:{Style.RESET_ALL}")
            for c in chunks:
                preview = c["text"][:80].replace("\n", " ")
                print(f"  [{c['chunk_id']:>3}] Page {c['page']:>2}: {preview}…")
            continue
 
        if question.lower() == "clear":
            history = []
            info("Conversation history cleared.")
            continue

        print(f"\n{Fore.CYAN}🔍 Retrieving relevant chunks …{Style.RESET_ALL}", end="", flush=True)
        retrieved = retrieve(question, chunks, idf, top_k=args.top_k)
        print(f" found {len(retrieved)} relevant chunk(s).")
 
        if show_sources:
            print_sources(retrieved)

     
        print(f"{Fore.CYAN}🤖 Generating answer with Claude …{Style.RESET_ALL}", end="", flush=True)
        try:
            answer = ask_gemini(question, retrieved, pdf_name, client, history)
            print(" " * 60, end="\r")  
        except Exception as e:
            print(f" {Fore.RED}ERROR: {e}{Style.RESET_ALL}")
            continue
 
    
        print(f"\n{Fore.GREEN}{Style.BRIGHT}🤖 Claude: {Style.RESET_ALL}")
        print(format_answer(answer))
 

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
 

        while len(history) > 24:  
            history.pop(0)
            history.pop(0)
 

        save_conversation(pdf_name, history)
 

if __name__ == "__main__":
    main()