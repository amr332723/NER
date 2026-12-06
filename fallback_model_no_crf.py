import matplotlib

matplotlib.use("Agg")
import pandas as pd, numpy as np, re, collections, seaborn as sns, matplotlib.pyplot as plt
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

sns.set_theme(style="whitegrid")
df = pd.read_csv(
    "ner_dataset.csv", encoding="latin1", keep_default_na=False, na_values=[""]
)
df["Sentence #"] = df["Sentence #"].ffill()
sents = (
    df.groupby("Sentence #", sort=False)
    .apply(lambda g: list(zip(g.Word.astype(str), g.POS, g.Tag)))
    .tolist()
)
TIM = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|(?:1[89]|20)\d{2})\b"
)


def feats(s, i):
    w, p, _ = s[i]
    f = {
        "b": 1,
        "w=" + w.lower(): 1,
        "title": w.istitle(),
        "upper": w.isupper(),
        "digit": w.isdigit(),
        "s3=" + w[-3:]: 1,
        "s2=" + w[-2:]: 1,
        "tim": bool(TIM.fullmatch(w)),
        "pos=" + p: 1,
    }
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(s):
            f[f"{d}:w={s[j][0].lower()}"] = 1
            f[f"{d}:pos={s[j][1]}"] = 1
            f[f"{d}:title"] = s[j][0].istitle()
        else:
            f[f"{d}:edge"] = 1
    return f


tr, te = train_test_split(sents, test_size=0.2, random_state=42)
h = FeatureHasher(2**20)


def build(S):
    X = h.transform(feats(s, i) for s in S for i in range(len(s)))
    y = [t for s in S for _, _, t in s]
    return X, np.array(y)


Xtr, ytr = build(tr)
Xte, yte = build(te)
clf = SGDClassifier(
    loss="log_loss", alpha=1e-6, max_iter=15, tol=None, random_state=0, n_jobs=-1
).fit(Xtr, ytr)
pred = clf.predict(Xte)


def spans(tags):
    out = set()
    st = None
    ty = None
    for i, t in enumerate(list(tags) + ["O"]):
        if st is not None and not (t.startswith("I-") and t[2:] == ty):
            out.add((st, i, ty))
            st = None
        if t.startswith("B-") or (t.startswith("I-") and st is None):
            st = i
            ty = t[2:]
    return out


lens = [len(s) for s in te]
off = np.cumsum([0] + lens)
cnt = collections.defaultdict(lambda: [0, 0, 0])
for k in range(len(te)):
    g = spans(yte[off[k] : off[k + 1]])
    p = spans(pred[off[k] : off[k + 1]])
    for sp in g | p:
        c = cnt[sp[2]]
        if sp in g and sp in p:
            c[0] += 1
        elif sp in p:
            c[1] += 1
        else:
            c[2] += 1
rows = []
for ty, (tp, fp, fn) in cnt.items():
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    F = 2 * P * R / max(P + R, 1e-9)
    rows.append((ty, P, R, F, tp + fn))
r = pd.DataFrame(
    rows, columns=["entity", "precision", "recall", "f1", "support"]
).sort_values("f1")
TP = sum(c[0] for c in cnt.values())
FP = sum(c[1] for c in cnt.values())
FN = sum(c[2] for c in cnt.values())
P = TP / (TP + FP)
R = TP / (TP + FN)
F = 2 * P * R / (P + R)
print("token acc", (pred == yte).mean(), "| all-O acc", (yte == "O").mean())
print("entity micro P/R/F1", round(P, 3), round(R, 3), round(F, 3))
print(r.round(3).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
r.set_index("entity")[["precision", "recall", "f1"]].plot.barh(ax=ax[0])
ax[0].set_xlim(0, 1)
ax[0].set_title("Entity-level P/R/F1")
ax[1].scatter(r.support, r.f1, s=80, color="darkorange")
for _, x in r.iterrows():
    ax[1].annotate(
        x.entity, (x.support, x.f1), xytext=(4, 4), textcoords="offset points"
    )
ax[1].set_xscale("log")
ax[1].set(xlabel="support (log)", ylabel="F1", title="Rare entity types perform worse")
plt.tight_layout()
plt.savefig("fig_f1.png", dpi=90)
plt.close()
labs = sorted(set(yte) - {"O"})
cm = confusion_matrix(yte, pred, labels=labs, normalize="true")
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labs, yticklabels=labs)
plt.title("Confusion matrix (token-level, no O)")
plt.savefig("fig_cm.png", dpi=90, bbox_inches="tight")
