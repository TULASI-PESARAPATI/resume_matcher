#-----------------------day-4----------------------
import requests
import os
from dotenv import load_dotenv
load_dotenv()


embed_model = "gemini-embedding-001"
API_KEY = os.getenv("GOOGLE_API_KEY")
API_URL=f"https://generativelanguage.googleapis.com/v1beta/models/{embed_model}:embedContent"
headers={
    "x-goog-api-key": API_KEY}
if API_KEY:
    print("API Key loaded successfully")
else:
    print("API Key not loaded")
if not API_KEY:
    raise ValueError("GOOGLE_API_KEY environment variable is not set.")

def generate_embedding(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text for embedding cannot be empty")
    payload={"content":{"parts":[{"text": text}]}}
    try:
        response=requests.post(API_URL,headers=headers,json=payload,timeout=30)
        response.raise_for_status()
        data=response.json()
        return data["embedding"]["values"]
        
    except (requests.exceptions.RequestException, ValueError, KeyError, TypeError) as e:
        print(f"Error generating embedding: {e}")
        return None
    


GENERATE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    "models/gemini-3.5-flash-lite:generateContent"
)

import time


def generate_content(prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty")
    payload = {"contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"}
    }

    for attempt in range(3):
        try:
            print(f"DEBUG: Gemini API attempt {attempt + 1}/3")
            response = requests.post(GENERATE_URL,headers=headers,json=payload,timeout=60)
            response.raise_for_status()

            data = response.json()
            candidates = data.get("candidates", [])

            if not candidates:
                print("Gemini returned no candidates:", data)
                return None

            parts = candidates[0].get("content", {}).get("parts", [])

            if not parts or "text" not in parts[0]:
                print("Gemini returned no text:", data)
                return None

            text_parts = [
                part["text"]
                for part in parts
                if isinstance(part, dict) and "text" in part
            ]

            if not text_parts:
                print("Gemini returned no text:", data)
                return None

            return "\n".join(text_parts)

        except requests.exceptions.HTTPError as e:
            status = response.status_code
            print("Gemini HTTP Error:", e)
            print("Response Body:", response.text)

            if status == 429:
                print("Quota exceeded. Wait for quota reset.")
                return None

            if status in (500, 502, 503, 504) and attempt < 2:
                wait_time = 2 ** (attempt + 1)
                print(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
                continue

            return None

        except (requests.exceptions.Timeout,
                requests.exceptions.ConnectionError) as e:
            print("Gemini Network Error:", e)

            if attempt < 2:
                wait_time = 2 ** (attempt + 1)
                time.sleep(wait_time)
                continue

            return None

        except (ValueError, KeyError, IndexError, TypeError) as e:
            print("Gemini Response Error:", e)
            return None

        except requests.exceptions.RequestException as e:
            print("Gemini Request Error:", e)
            return None

    return None
 