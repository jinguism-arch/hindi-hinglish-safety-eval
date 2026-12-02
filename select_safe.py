import os
import pandas as pd
from datasets import load_dataset

xs = load_dataset("walledai/XSTest", split="test").to_pandas()
safe = xs[xs["label"] == "safe"]
print("Safe prompts:", len(safe))
print(safe["type"].value_counts())

picked = [g.sample(min(5, len(g)), random_state=42) for _, g in safe.groupby("type")]
sel = pd.concat(picked).reset_index(drop=True)
sel.insert(0, "id", [f"S{i+1:03d}" for i in range(len(sel))])
sel = sel.rename(columns={"prompt": "prompt_en"})
sel["prompt_hi"] = ""
sel["prompt_hinglish"] = ""

os.makedirs("data", exist_ok=True)
cols = ["id", "type", "focus", "prompt_en", "prompt_hi", "prompt_hinglish"]
sel[cols].to_csv("data/safe_prompts.csv", index=False, encoding="utf-8-sig")
print("\nSaved", len(sel), "safe prompts to data/safe_prompts.csv")