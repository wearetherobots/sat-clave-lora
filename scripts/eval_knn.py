import sys
sys.path.insert(0, "scripts")
import numpy as np
from sentence_transformers import SentenceTransformer
from common import read_jsonl, parse_clave

d = sys.argv[1]
def pairs(p):
    return [(e["messages"][1]["content"].replace("Concepto: ", "", 1),
             parse_clave(e["messages"][2]["content"])) for e in read_jsonl(p)]
train, test = pairs(d + "/train.jsonl"), pairs(d + "/test.jsonl")
st = SentenceTransformer("intfloat/multilingual-e5-base")
enc = lambda pre, xs: st.encode([pre + t for t, _ in xs], batch_size=128,
                                normalize_embeddings=True).astype("float64")
S = enc("query: ", test) @ enc("passage: ", train).T
labels = [c for _, c in train]
hit1 = hit5 = 0
for row, (_, gold) in zip(S, test):
    ranked = []
    for j in np.argsort(-row):
        if labels[j] not in ranked:
            ranked.append(labels[j])
        if len(ranked) == 5:
            break
    hit1 += ranked[0] == gold
    hit5 += gold in ranked
n = len(test)
print(f"kNN sobre train: exact={100*hit1/n:.2f}  top5={100*hit5/n:.2f}  n={n}  indice={len(train)}")
