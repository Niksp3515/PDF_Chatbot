from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from google import genai
import numpy as np
import torch
load_dotenv()

clinet = genai.Client()
def get_embedding(texts):
    response = clinet.models.embed_content(
        model='gemini-embedding-001',
        contents=texts
    )
    return np.array(response['embeddings'],dtype=np.float32)

documents = [
    "I love cricket",
    "I enjoy playing football",
    "Tennis is a great sport",
    "I eat pizza",
    "Burgers are tasty",
    "I like to eat pasta"
]