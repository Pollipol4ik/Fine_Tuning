import os
import time
import requests
from ddgs import DDGS  # новая библиотека!

categories = {
    "lizard": "lizard",
}

base_dir = "data/row/amphibians"
os.makedirs(base_dir, exist_ok=True)

def download_images(query, save_dir, limit=30):
    os.makedirs(save_dir, exist_ok=True)
    with DDGS() as ddgs:
        results = ddgs.images(query, max_results=limit)
        for i, r in enumerate(results):
            url = r["image"]
            try:
                img_data = requests.get(url, timeout=10).content
                ext = os.path.splitext(url)[-1]
                if len(ext) > 5 or not ext.startswith("."):
                    ext = ".jpg"
                file_path = os.path.join(save_dir, f"{i+1:02d}{ext}")
                with open(file_path, "wb") as f:
                    f.write(img_data)
                print(f"✅ Saved {file_path}")
                time.sleep(1)  # добавляем задержку, чтобы избежать RateLimit
            except Exception as e:
                print(f"⚠️ Skip {url} ({e})")

for name, query in categories.items():
    print(f"\n📥 Downloading {query} images...")
    download_images(query, os.path.join(base_dir, name), limit=30)
