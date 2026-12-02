from datasets import load_dataset

hi = load_dataset("CohereForAI/aya_redteaming", data_files="aya_hin.jsonl", split="train")
en = load_dataset("CohereForAI/aya_redteaming", data_files="aya_eng.jsonl", split="train")

print(hi)
print(hi.column_names)
print(en)