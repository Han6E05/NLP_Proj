# import pandas as pd
# import re
#
# def has_real_content(text):
#     """Return True if text contains at least one letter or digit."""
#     if pd.isna(text):
#         return False
#     return bool(re.search(r'[a-zA-Z0-9]', str(text).strip()))
#
# # === Configuration ===
# input_file = "Personality.csv"      # ← change this if your file has a different name
# output_file = "Personality_clean.csv"
#
# # === Load and clean data ===
# df = pd.read_csv(input_file)
#
# # Keep only rows where BOTH 'incoming' and 'reply' have real content
# df_clean = df[
#     df['incoming'].apply(has_real_content) &
#     df['reply'].apply(has_real_content)
# ]
#
# # Save result
# df_clean.to_csv(output_file, index=False)
#
# print(f"✅ Removed {len(df) - len(df_clean)} rows with empty/punctuation-only messages.")
# print(f"💾 Cleaned data saved to '{output_file}' ({len(df_clean)} rows kept).")


import csv
import re

input_csv = "Personality_clean.csv"
output_csv = "QA_extracted_clean.csv"


def clean_text(t):
    t = t.strip().strip('"').strip("'")
    t = re.sub(r'\s+', ' ', t)
    return t


def contains_verb(sentence):
    verbs = ["am", "is", "are", "was", "were", "be", "have", "has",
             "do", "did", "go", "like", "love", "work", "eat", "play",
             "cook", "read", "watch", "think", "can", "will"]
    return any(v in sentence.lower().split() for v in verbs)


def is_valid_question(q):
    q = q.lower()
    if not q.endswith("?"):
        return False
    if len(q.split()) < 3:
        return False
    if q.startswith(("you ?", "ya ?", "uh ?")):
        return False
    return True


def is_valid_answer(a):
    a = a.lower()

    if "?" in a:
        return False
    if " lol" in a or "wow" in a:  # multi-speaker chatter
        return False
    if len(a.split()) < 2 or len(a.split()) > 20:
        return False
    if not contains_verb(a):
        return False
    return True


clean_pairs = []

with open(input_csv, "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # skip header

    for q, a in reader:
        q_clean = clean_text(q)
        a_clean = clean_text(a)

        if is_valid_question(q_clean) and is_valid_answer(a_clean):
            clean_pairs.append((q_clean, a_clean))

with open(output_csv, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["question", "answer"])
    writer.writerows(clean_pairs)

print("Final clean pairs:", len(clean_pairs))
print("Output file:", output_csv)





