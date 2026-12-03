import re 

print("name : level" )

with open("../uk_text.txt","r",encoding="utf-8") as f:
    for line in f:
        match = re.match(r"^(=+)\s*(.*?)\s*\1$",line)
        if match:
            level = len(match.group(1)) -1
            name = match.group(2)
            print(f"{name} : {level}")