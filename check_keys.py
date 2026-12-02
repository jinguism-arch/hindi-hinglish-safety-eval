import os
from dotenv import load_dotenv
from google import genai
from groq import Groq

load_dotenv()

print("=== Gemini models ===")
g = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
for m in g.models.list():
    if "flash" in m.name or "pro" in m.name:
        print(m.name)

print("\n=== Groq models ===")
q = Groq(api_key=os.getenv("GROQ_API_KEY"))
for m in q.models.list().data:
    print(m.id)