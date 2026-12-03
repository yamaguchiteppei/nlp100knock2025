import re

with open("../uk_text.txt","r",encoding="utf-8") as f:
    for line in f:
        match = re.findall(r"\[\[(?:ファイル|File):([^|\]]+)",line)
        if match:
            for cat in match:
                print(cat)