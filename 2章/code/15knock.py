import sys

n = int(sys.argv[2])

with open(sys.argv[1], "r") as f:
    lines = f.readlines()

size = len(lines) // n
remainder = len(lines) % n

start = 0

for i in range(n):
    end = start + size + (1 if i < remainder else 0)

    with open(f"part_{i + 1}.txt", "w") as f:
        f.writelines(lines[start:end])

    start = end