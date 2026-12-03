import re
with open("../uk_text.txt","r",encoding="utf-8") as f:
    for line in f:
        match = re.match(r"\[\[Category:(.+?)\]\]",line)
        if match:
            print(match.group(1).split("|")[0])