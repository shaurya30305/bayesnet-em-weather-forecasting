import random
random.seed(42)
def s(p): return "true" if random.random() < p else "false"
rows = []
for _ in range(400):
    a = s(0.7); b = s(0.4)
    pc = {("true","true"):0.9,("true","false"):0.6,
          ("false","true"):0.3,("false","false"):0.1}[(a,b)]
    c = s(pc)
    rec = [a, b, c]
    for i in range(len(rec)):              # mask ~12% of cells
        if random.random() < 0.12: rec[i] = "?"
    rows.append(",".join(rec))
open("tests/sample.dat","w").write("\n".join(rows)+"\n")
print("wrote", len(rows), "records")
