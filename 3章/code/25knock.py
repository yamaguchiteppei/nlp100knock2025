import re

with open("../uk_text.txt", "r", encoding="utf-8") as f:
    text = f.read()

match = re.search(
    r"\{\{基礎情報.*?\n(.*?)\n\}\}",
    text,
    re.DOTALL
)

if match:
    template = match.group(1)

    fields = re.findall(
        r"^\|([^=\n]+?)=[ \t]*(.*?)(?=^\||\Z)",
        template,
        re.DOTALL | re.MULTILINE
    )

    info = {}

    for key, value in fields:
        info[key.strip()] = value.strip()

    print(info)