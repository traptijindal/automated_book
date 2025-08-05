import asyncio
from dotenv import load_dotenv
from playwright.async_api import async_playwright
import chromadb
import speech_recognition as sr
import os
import requests


load_dotenv(dotenv_path=".env") 
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")



# models = client.models.list()
# print([model.id for model in models.data])
# --- ChromaDB Initialization (for versioning/search) ---
chroma_client = chromadb.Client()
collection = chroma_client.create_collection("book_versions")

# --- Scraping + Screenshot ---
async def scrape_and_screenshot(url, screenshot_path, css_selector="body"):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.goto(url)
        # Save Screenshot
        await page.screenshot(path=screenshot_path, full_page=True)
        # Extract Chapter Text
        element = await page.query_selector(css_selector)
        text = await element.inner_text() if element else ""
        await browser.close()
        return text

# --- RL-Based Reward System Stub ---
def rl_reward(current_text, human_feedback):
    feedback = human_feedback.lower()

    positive_keywords = ["good", "great", "excellent", "well done", "nice", "approve", "perfect", "love"]
    negative_keywords = ["bad", "poor", "wrong", "hate", "dislike", "reject", "terrible", "needs improvement"]
    neutral_keywords = ["okay", "fine", "average", "neutral"]

    if any(word in feedback for word in positive_keywords):
        return 1  # Positive reward
    elif any(word in feedback for word in negative_keywords):
        return -1  # Negative reward
    elif any(word in feedback for word in neutral_keywords):
        return 0  # Neutral feedback, no reward change
    else:
        # If feedback is unclear or empty, assign neutral reward
        return 0


# --- AI Chapter Spin (Writing) ---
def ai_writer(chapter_text, instructions="Spin this text as a modern YA novel."):
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json"
}

    payload = {
        "model": "mistralai/mistral-7b-instruct",  # You can change this to another model if needed
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that rewrites text in a more engaging way."},
            {"role": "user", "content": f"{instructions}\n\n{chapter_text}"}
        ],
        "max_tokens": 1500
    }

    response = requests.post(url, headers=headers, json=payload)

    if response.status_code == 200:
        return response.json()['choices'][0]['message']['content'].strip()
    else:
        return f"Error: {response.status_code} - {response.text}"


# --- AI Reviewer ---
def ai_reviewer(spun_text):
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json"
}

    payload = {
        "model": "mistralai/mistral-7b-instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful reviewer assistant."},
            {"role": "user", "content": f"Review and improve this chapter:\n{spun_text}"}
        ],
        "max_tokens": 1500
    }

    response = requests.post(url, headers=headers, json=payload)

    if response.status_code == 200:
        return response.json()['choices'][0]['message']['content']
    else:
        return f"Error: {response.status_code} - {response.text}"



# --- Save Version with ChromaDB ---
def save_version(content, metadata):
    doc_id = metadata.get("version", "v0")
    collection.add(documents=[content], metadatas=[metadata], ids=[doc_id])

# --- Semantic Search ---
def search_versions(query):
    results = collection.query(query_texts=[query])
    return results

# --- Voice Support (using SpeechRecognition) ---
def get_voice_input():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Speak now:")
        audio = r.listen(source)
    try:
        text = r.recognize_google(audio)
        print(f"You said: {text}")
        return text
    except Exception as e:
        print("Sorry, could not recognize your voice.")
        return ""
    
    # --- AI Question Answering ---
def answer_question(question, context_text):
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "mistralai/mistral-7b-instruct",  # Use other models like Claude or GPT if preferred
        "messages": [
            {"role": "system", "content": "You are an assistant that answers questions based only on the provided context."},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion:\n{question}"}
        ],
        "max_tokens": 1000
    }

    response = requests.post(url, headers=headers, json=payload)

    if response.status_code == 200:
        return response.json()['choices'][0]['message']['content'].strip()
    else:
        return f"Error: {response.status_code} - {response.text}"


# --- Main Automation Sequence ---
async def main(url):
    # 1. Scrape
    raw_text = await scrape_and_screenshot(url, "chapter.png")
    save_version(raw_text, {"stage": "raw", "version": "v1"})
    print("\n✅ Raw Text Extracted:\n" + "-"*60)
    print(raw_text[:1000] + "\n...")  # Print first 1000 chars for brevity
    print("-"*60)

    # 2. AI Writer
    spun_text = ai_writer(raw_text)
    save_version(spun_text, {"stage": "ai_written", "version": "v2"})
    print("\n✍️ AI-Rewritten Version (Engaging Style):\n" + "-"*60)
    print(spun_text)
    print("-"*60)

    # 3. AI Review
    reviewed_text = ai_reviewer(spun_text)
    save_version(reviewed_text, {"stage": "ai_reviewed", "version": "v3"})
    print("\n🔍 AI-Reviewed Version (Final Polish):\n" + "-"*60)
    print(reviewed_text)
    print("-"*60)

    # 4. Human-in-the-loop
    human_feedback = get_voice_input()
    reward = rl_reward(reviewed_text, human_feedback)
    print(f"\n🎤 Human Feedback Score (RL Reward): {reward}\n")

    # 5. Search versions (Optional demo)
    results = search_versions("modern rephrasing of chapter 1")
    print("\n📚 Version Search Results:\n" + "-"*60)
    print(results)
    print("-"*60)

        # 6. Ask a question about the chapter
    print("\n❓ Ask a question about the chapter (or press Enter to skip):")
    user_question = get_voice_input() or input("Type your question here: ")

    if user_question.strip():
        answer = answer_question(user_question, reviewed_text)
        print("\n🤖 Answer to your question:\n" + "-"*60)
        print(answer)
        print("-"*60)


if __name__ == "__main__":
    url = "https://en.wikisource.org/wiki/The_Gates_of_Morning/Book_1/Chapter_1"
    asyncio.run(main(url))