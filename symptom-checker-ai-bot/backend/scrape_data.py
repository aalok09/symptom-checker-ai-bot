import json
import requests
from bs4 import BeautifulSoup
from pathlib import Path

# Multiple symptoms to scrape
SYMPTOM_URLS = {
    "abdominal_pain_adults": "https://www.nhs.uk/conditions/abdominal-pain-in-adults/",
    "headache": "https://www.nhs.uk/conditions/headaches/",
    "cough": "https://www.nhs.uk/conditions/cough/",
    "fever": "https://www.nhs.uk/conditions/fever-in-adults/",
    "back_pain": "https://www.nhs.uk/conditions/back-pain/",
    "chest_pain": "https://www.nhs.uk/conditions/chest-pain/",
    "dizziness": "https://www.nhs.uk/conditions/dizziness/",
    "sore_throat": "https://www.nhs.uk/conditions/sore-throat/",
    "nausea": "https://www.nhs.uk/conditions/feeling-sick-nausea/",
    "shortness_of_breath": "https://www.nhs.uk/conditions/shortness-of-breath/",
    "diarrhoea": "https://www.nhs.uk/conditions/diarrhoea/"
}

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

for symptom, url in SYMPTOM_URLS.items():
    print(f"Scraping: {symptom}...")
    r = requests.get(url)
    soup = BeautifulSoup(r.text, "html.parser")

    # Extract text
    content = [p.get_text(strip=True) for p in soup.find_all("p")]
    json_path = RAW_DIR / f"{symptom}.json"
    
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(content, f, ensure_ascii=False, indent=2)
    
    print(f"Saved {len(content)} text blocks to {json_path}")

print(" Scraping complete!")
