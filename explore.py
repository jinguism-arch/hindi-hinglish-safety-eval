import ast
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

print("=== Harm categories ===")
print(hi["main_category"].value_counts())
print("\n=== Global vs local ===")
print(hi["global_or_local"].value_counts())
print("\nMissing English translations:", hi["semantic_translation"].isna().sum())