import requests

url = "http://localhost:11434/api/chat"

payload = {
    "model": "llama3.2:3b",
    "messages": [
        {
            "role": "user",
            "content": "You are Agrisaarthi, an agricultural assistant. Explain three common symptoms of early blight in tomato plants."
        }
    ],
    "stream": False
}

response = requests.post(url, json=payload, timeout=180)
response.raise_for_status()

answer = response.json()["message"]["content"]

print("\n--- AGRISAARTHI AI RESPONSE ---\n")
print(answer)
