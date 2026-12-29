import requests
import os
from dotenv import load_dotenv

load_dotenv()

base_url = os.getenv("LM_BASE_URL", "http://127.0.0.1:1234/v1")
model = os.getenv("MODEL_ID", "llama-2-7b-chat-hf")

print(f"🔍 Testing connection to {base_url}/models ...")

try:
    # Test model listing
    resp = requests.get(f"{base_url}/models", timeout=10)
    print(f"GET /models -> {resp.status_code}")
    print(resp.text[:400])  # show first part of response
except Exception as e:
    print(f"❌ Error connecting to {base_url}:\n{e}")
    exit()

# If reachable, test a simple chat completion
print("\n🧠 Sending small test prompt...")
headers = {"Content-Type": "application/json"}
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "Say hello, this is a test."}],
    "temperature": 0.2
}

try:
    resp = requests.post(f"{base_url}/chat/completions", json=payload, headers=headers, timeout=30)
    print(f"POST /chat/completions -> {resp.status_code}")
    print(resp.text[:400])
except Exception as e:
    print(f"❌ Error sending prompt:\n{e}")
