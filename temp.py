
import os
from dotenv import load_dotenv

load_dotenv(override=True)

key = os.getenv("GROQ_API_KEY")
print("Key (primeros 10 chars):", repr(key[:10]) if key else None)
print("Largo:", len(key) if key else 0)

from groq import Groq

client = Groq(api_key=key)
resp = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": "hola"}],
)
print(resp.choices[0].message.content)