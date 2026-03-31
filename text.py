import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("GOOGLE_API_KEY")

print(f"Testing Key: {key[:5]}...{key[-5:]}") # Prints first/last 5 chars to verify

genai.configure(api_key=key)
model = genai.GenerativeModel('gemini-2.5-flash')

try:
    response = model.generate_content("Hello")
    print("✅ Key is Valid! Response:", response.text)
except Exception as e:
    print("❌ Key is Invalid!")
    print(e)