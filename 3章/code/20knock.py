import gzip
import json

uk_text = None

with gzip.open("jawiki-country.json.gz","rt",encoding="utf-8") as f:
    for line in f:
        article = json.loads(line)
        if article["title"] == "イギリス":
            uk_text = article["text"]
            print(article["text"])

with open("../uk_text.txt","w",encoding="utf-8") as f:
    f.write(uk_text)