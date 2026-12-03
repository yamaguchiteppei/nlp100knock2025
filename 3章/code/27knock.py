import re

info = {}

with open("../uk_text.txt", "r", encoding="utf-8") as f:
    text = f.read()

template = re.search(
    r"\{\{基礎情報.*?\n(.*?)\n\}\}",
    text,
    re.DOTALL
)

if template:
    lines = template.group(1)

    fields = re.findall(
        r"^\|([^=\n]+?)=[ \t]*(.*?)(?=^\||\Z)",
        lines,
        re.DOTALL | re.MULTILINE
    )

    for key, value in fields:
        # 26：強調マークアップの除去
        value = re.sub(r"'{2,5}", "", value)

        # 27：パイプ付き内部リンクの除去
        value = re.sub(
            r"\[\[([^|\]]+)\|([^]]+)\]\]",
            r"\2",
            value
        )

        # 27：通常の内部リンクの除去
        value = re.sub(r"\[\[([^]]+)\]\]", r"\1", value)

        info[key.strip()] = value.strip()

for key, value in info.items():
    print(key, ":", value)