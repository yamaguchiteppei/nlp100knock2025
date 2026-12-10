
import json
import sys
from collections import Counter

import spacy
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

nlp = spacy.load("ja_ginza")

word_counts = Counter()

texts = []

with open("cleaned_articles.jsonl", "r", encoding="utf-8") as f:

    for line in f:

        article = json.loads(line)
        text = article["text"]

        for part in text.splitlines():

            if not part.strip():
                continue

            for i in range(0, len(part), 10000):
                texts.append(part[i:i + 10000])


for doc in nlp.pipe(texts, batch_size=100):

    for token in doc:

        if token.is_punct or token.is_space:
            continue

        word_counts[token.text] += 1

sorted_words = word_counts.most_common()

ranks = range(1, len(sorted_words) + 1)
frequencies = [count for word, count in sorted_words]

plt.figure(figsize=(10, 6))
plt.plot(ranks, frequencies)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Rank")
plt.ylabel("Frequency")
plt.title("Zipf's Law")

plt.grid(True)
plt.savefig("out/knock39.png")
plt.show()