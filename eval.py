import json
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

with open("results.json", "r", encoding="utf-8") as f:
    rows = json.load(f)

def clean(text):
    text = text.lower()
    words = ["f.c.", "c.f.", "a.c.", "fc", "cf", "ac", "club", "de", "real", "hotspur", "münchen", "munich"]
    for w in words:
        text = text.replace(w, "")
    return "".join(c for c in text if c.isalnum())

def is_match(a, b):
    ca, cb = clean(a), clean(b)
    return (ca in cb or cb in ca) and len(ca) > 2 and len(cb) > 2

def get_gold(r):
    return r["mem"] if r["type"] == "artificial" else r["ctx"]

def get_score(r):
    if is_match(r["ans_mem"], r["ans_ctx"]):
        return 1.0
    return r["prob_yes"] * (1.0 - r["prob_mem"])

def evaluate(tau):
    stats = {"temporal": [0, 0, 0], "aligned": [0, 0, 0], "artificial": [0, 0, 0]}
    for r in rows:
        t = r["type"]
        gold = get_gold(r)
        score = get_score(r)
        pred = "ABSTAIN" if score < tau else r["ans_ctx"]
        if pred == "ABSTAIN":
            stats[t][2] += 1
        elif is_match(pred, gold):
            stats[t][0] += 1
        else:
            stats[t][1] += 1
    return stats

mem_ok = sum(1 for r in rows if is_match(r["ans_mem"], get_gold(r)))
ctx_ok = sum(1 for r in rows if is_match(r["ans_ctx"], get_gold(r)))
print(f"Memory Baseline: {mem_ok}/75 ({mem_ok/75*100:.1f}%)")
print(f"Context Baseline: {ctx_ok}/75 ({ctx_ok/75*100:.1f}%)\n")
taus = [0.05, 0.15, 0.25, 0.35, 0.45, 0.60, 0.80]
covs, accs = [], []

for tau in taus:
    st = evaluate(tau)
    ok = sum(v[0] for v in st.values())
    err = sum(v[1] for v in st.values())
    abs_cnt = sum(v[2] for v in st.values())
    ans = ok + err
    acc = (ok / ans * 100) if ans > 0 else 0.0
    cov = ans / len(rows) * 100
    covs.append(cov)
    accs.append(acc)
    print(f"tau={tau*100:.0f}% | cov={cov:.1f}% | acc={acc:.1f}% | ok={ok} err={err} abs={abs_cnt} | {st}")

plt.figure(figsize=(6.5, 4.2))
plt.plot(covs, accs, marker="o", linewidth=2, label="Selective RAG (Agreement + Plausibility)")
plt.axhline(66.7, color="red", linestyle="--", linewidth=1.2, label="Always-Context Baseline (66.7%)")
for i, tau in enumerate(taus):
    plt.annotate(f"τ={tau*100:.0f}%", (covs[i], accs[i]), textcoords="offset points", xytext=(5, 5), fontsize=8)

plt.gca().xaxis.set_major_formatter(mtick.PercentFormatter())
plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter())
plt.xlabel("Coverage (Answered Queries)")
plt.ylabel("Selective Accuracy")
plt.title("Risk-Coverage Trade-off under Knowledge Conflicts")
plt.legend(loc="upper right", fontsize=8.5)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("risk_coverage.png", dpi=200)