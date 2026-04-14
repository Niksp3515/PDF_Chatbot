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
    return response.embeddings[0].values

sentence = [
    "Cricket is a sport involving physical activity, teams, and competition",
    "Football is a sport that requires players to score goals in a competitive match",
    "Pizza is a traditional Italian food made with cheese and dough"
]
embeddings = [get_embedding(s) for s in sentence]

print('='*60)

def cosine_similarity(vec1,vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)

    return np.dot(vec1,vec2)/(np.linalg.norm(vec1)*np.linalg.norm(vec2))

sim_1_2 = cosine_similarity(embeddings[0],embeddings[1])
sim_1_3 =  cosine_similarity(embeddings[0],embeddings[2])
#
# print("Cricket vs Football:", sim_1_2)
# print("Cricket vs Pizza:", sim_1_3)


print('='*60)
query = 'sports'
query_embedding = get_embedding(query)
scores = []

for i,emb in enumerate(embeddings):
    score = cosine_similarity(query_embedding,emb)
    scores.append((sentence[i],score))
scores.sort(key=lambda x : x[1],reverse=True)
print(type(scores))
print("Most relevant sentence:")
print(scores[0])




# result = get_embedding(['Hello World','My name is'])
# print(result.embeddings)
# print('='*60)
# new_result = torch.tensor([e.values for e in result.embeddings])
# print(new_result)
# prob = torch.nn.functional.softmax(new_result, dim=0)
# print(prob)