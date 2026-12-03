with open("../uk_text.txt","r",encoding="utf-8") as f:
    for line in f:
        if "[[Category:" in line:
            print(line)