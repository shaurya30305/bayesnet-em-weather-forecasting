#!/usr/bin/env python3
# Checks the learned network: no unknown (-1) params remain, every
# distribution sums to 1, and EM recovered the planted parameters
# (data was generated with P(A=true)=0.7, P(B=true)=0.4).
import re, sys

txt = open("solved_hailfinder.bif").read()
assert "-1" not in txt, "unsolved (-1) parameters remain"

# pull each probability block's numbers
blocks = re.findall(r"probability\s*\(([^)]*)\)\s*\{(.*?)\};", txt, re.S)
assert blocks, "no probability blocks parsed"

def nums(s): return [float(x) for x in re.findall(r"-?\d+\.\d+", s)]

ok = True
for head, body in blocks:
    vals = nums(body)
    # numbers come in rows of 2 (binary vars); each row must sum ~1
    for i in range(0, len(vals), 2):
        pair = vals[i:i+2]
        if abs(sum(pair) - 1.0) > 1e-3:
            print(f"  FAIL distribution {head.strip()} row {pair} sums to {sum(pair)}"); ok = False
    for v in vals:
        if not (0.0 <= v <= 1.0): print(f"  FAIL prob out of range: {v}"); ok = False

# recovery checks
pa = nums(dict((h.strip(), b) for h, b in blocks)["A"])[0]
pb = nums(dict((h.strip(), b) for h, b in blocks)["B"])[0]
print(f"  P(A=true) learned = {pa:.3f}  (planted 0.700)")
print(f"  P(B=true) learned = {pb:.3f}  (planted 0.400)")
if abs(pa - 0.7) > 0.05: print("  FAIL: P(A) not recovered"); ok = False
if abs(pb - 0.4) > 0.05: print("  FAIL: P(B) not recovered"); ok = False

print("  ALL CHECKS PASSED" if ok else "  CHECKS FAILED")
sys.exit(0 if ok else 1)
