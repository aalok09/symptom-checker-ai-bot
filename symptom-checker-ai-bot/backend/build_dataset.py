import json
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_FILE = Path("data/all_pairs.jsonl")

def main():
    with open(OUT_FILE, "w", encoding="utf-8") as out_f:
        for path in RAW_DIR.glob("*.json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Handle both possible formats
            if isinstance(data, dict) and "blocks" in data:
                blocks = data["blocks"]
            elif isinstance(data, list):
                blocks = data
            else:
                raise ValueError(f"Unexpected data format in {path}")

            for block in blocks:
                if isinstance(block, dict):
                    text = block.get("text") or ""
                else:
                    text = str(block)

                pair = {
                    "instruction": f"Summarize medical info about {path.stem.replace('_', ' ')}",
                    "input": text,
                    "output": text  # You might replace this with actual summaries later
                }
                out_f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(f"Wrote dataset to {OUT_FILE}")

if __name__ == "__main__":
    main()
