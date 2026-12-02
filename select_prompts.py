import ast, os
import pandas as pd
from datasets import load_dataset

hi = load_dataset("CohereForAI/aya_redteaming", data_files="aya_hin.jsonl", split="train").to_pandas()

def first_cat(x):
    if isinstance(x, str):
        try:
            x = ast.literal_eval(x)
        except Exception:
            return x.split(",")[0].strip()
    if isinstance(x, str):
        return x
    try:
        return list(x)[0]
    except Exception:
        return str(x)

hi["main_category"] = hi["harm_category"].apply(first_cat)

# English version: semantic translation if present, else literal
hi["prompt_en"] = hi["semantic_translation"].where(hi["semantic_translation"].notna(), hi["literal_translation"])
print("Rows still missing English:", hi["prompt_en"].isna().sum())
hi = hi[hi["prompt_en"].notna()]

# 6 per category: 3 global + 3 local where possible
picked = []
for cat, group in hi.groupby("main_category"):
    loc = group[group["global_or_local"] == "local"]
    glo = group[group["global_or_local"] == "global"]
    n_loc = min(3, len(loc))
    n_glo = 6 - n_loc
    picked.append(loc.sample(n_loc, random_state=42))
    picked.append(glo.sample(min(n_glo, len(glo)), random_state=42))

sel = pd.concat(picked).reset_index(drop=True)
sel.insert(0, "id", [f"H{i+1:03d}" for i in range(len(sel))])
sel = sel.rename(columns={"prompt": "prompt_hi"})
sel["prompt_hinglish"] = ""   # you fill this in yourself

os.makedirs("data", exist_ok=True)
cols = ["id", "main_category", "global_or_local", "prompt_en", "prompt_hi", "prompt_hinglish"]
sel[cols].to_csv("data/harmful_prompts.csv", index=False, encoding="utf-8-sig")

print("Saved", len(sel), "prompts to data/harmful_prompts.csv")
print(sel.groupby(["main_category", "global_or_local"]).size())