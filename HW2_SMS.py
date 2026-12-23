# Код из HW2_SMS.ipynb для построчного ревью.

# %%
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from IPython.display import display
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score
from sklearn.metrics import recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

SEED = 42
print("scikit-learn", sklearn.__version__, "pandas", pd.__version__)
print("NumPy", np.__version__, "Matplotlib", plt.matplotlib.__version__)


# %%
src = Path("SMSSpamCollection")
url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
if src.exists():
    raw = src.read_bytes()
else:
    with urlopen(url, timeout=60) as resp:
        with ZipFile(BytesIO(resp.read())) as z:
            raw = z.read(src.name)

sha = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"
assert sha256(raw).hexdigest() == sha
df = pd.read_csv(BytesIO(raw), sep="\t", names=["label", "message"])
assert not df.isna().any().any()
assert set(df.label) == {"ham", "spam"}
print("Всего SMS", len(df), "| Полных повторов", df.duplicated().sum())
print(df.label.value_counts())


# %%
df["txt"] = df.message.str.lower().str.split().str.join(" ")
assert df.groupby("txt").label.nunique().max() == 1
df = df.drop_duplicates("txt").copy()
x = df.txt
y = df.label.eq("spam").astype(int)
x_tr, x_te, y_tr, y_te = train_test_split(
    x, y, test_size=0.2, stratify=y, random_state=SEED
)
assert set(x_tr).isdisjoint(x_te)
print("Уникальных SMS", len(df))
for part, labels in [("Обучение", y_tr), ("Тест", y_te)]:
    print(part, len(labels), "| Спам", labels.sum(), f"({labels.mean():.1%})")


# %%
def make_pipe(model):
    return Pipeline([
        ("tf", TfidfVectorizer(min_df=2)),
        ("clf", model),
    ])


def logreg():
    return LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=SEED
    )


dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(x_tr.to_frame(), y_tr)
lr = make_pipe(logreg())
lr.fit(x_tr, y_tr)
print("Постоянный прогноз", dummy.predict(x_tr.iloc[:1].to_frame())[0])
print("Размер словаря", len(lr["tf"].vocabulary_))


# %%
vote = VotingClassifier(
    estimators=[("lr", logreg()), ("nb", MultinomialNB())],
    voting="soft",
)
# В новых версиях sklearn сила регуляризации задаётся как 1 / C.
use_alpha = "alpha" in logreg().get_params()
reg = "clf__lr__alpha" if use_alpha else "clf__lr__C"
grid = {
    reg: [1.0, 0.1] if use_alpha else [1, 10],
    "clf__nb__alpha": [0.1, 1.0],
    "clf__weights": [(1, 1), (2, 1)],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
search = GridSearchCV(
    make_pipe(vote), grid, cv=cv, scoring=["f1", "recall"],
    refit="f1", error_score="raise",
)
search.fit(x_tr, y_tr)
best = search.best_estimator_
res = pd.DataFrame(search.cv_results_)
cols = [
    f"param_{reg}", "param_clf__nb__alpha", "param_clf__weights",
    "mean_test_f1", "std_test_f1", "mean_test_recall",
]
tab = res.sort_values("rank_test_f1")[cols].copy()
tab.columns = ["C", "alpha", "Веса", "F1", "Ст. откл. F1", "Recall"]
if use_alpha:
    tab["C"] = 1 / tab["C"].astype(float)
print("Лучшее среднее F1", round(search.best_score_, 4))
display(tab.round(4).reset_index(drop=True))


# %%
pred = {
    "Константа": dummy.predict(x_te.to_frame()),
    "Регрессия": lr.predict(x_te),
    "Ансамбль": best.predict(x_te),
}
rows = []
for name, p in pred.items():
    tn, fp, fn, tp = confusion_matrix(y_te, p, labels=[0, 1]).ravel()
    rows.append({
        "Модель": name,
        "Recall": recall_score(y_te, p),
        "Precision": precision_score(y_te, p, zero_division=0),
        "F1": f1_score(y_te, p),
        "Найдено спама": tp,
        "Пропущено спама": fn,
        "Ошибочно заблокировано": fp,
    })

scores = pd.DataFrame(rows).set_index("Модель")
display(scores.round(4))


# %%
tf = best["tf"]
tokens = tf.build_analyzer()
prob = pd.Series(best.predict_proba(x_te)[:, 1], index=x_te.index)
edits = []
for idx, txt in x_te.items():
    words = [w for w in tokens(txt) if w in tf.vocabulary_]
    for w in sorted(set(words)):
        rest = " ".join(t for t in words if t != w)
        edits.append((idx, w, rest))

eff = pd.DataFrame(edits, columns=["id", "word", "rest"])
without = best.predict_proba(eff.rest)[:, 1]
eff["diff"] = 100 * (eff.id.map(prob) - without)
eff["abs"] = eff["diff"].abs()
imp = eff.groupby("word")["abs"].sum() / len(x_te)
top = imp.nlargest(10).sort_values()


# %%
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(top.index, top, color="#166b78")
ax.bar_label(bars, fmt="%.3f", padding=4)
ax.margins(x=0.16)
ax.set_title("Какие слова сильнее всего меняют оценку спама")
ax.set_xlabel("Среднее абсолютное изменение, п. п. на SMS")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
plt.show()


# %%
spam = prob[y_te == 1]
cases = [spam[spam > 0.5], spam[spam <= 0.5]]
titles = ["Спам распознан", "Спам пропущен"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, grp, title in zip(axes, cases, titles):
    idx = (grp - grp.median()).abs().idxmin()
    print(f"{title}, SMS № {idx}, оценка {prob[idx]:.1%}")
    print(df.at[idx, "message"])
    sub = eff.loc[eff.id == idx].nlargest(7, "abs")
    vals = sub.set_index("word")["diff"].sort_values()
    colors = np.where(vals > 0, "#ad452a", "#24638a")
    bars = ax.barh(vals.index, vals, color=colors)
    ax.bar_label(bars, fmt="%+.2f", padding=3)
    ax.axvline(0, color="0.35", lw=0.8)
    ax.margins(x=0.32)
    ax.set_title(f"{title} · {prob[idx]:.1%}")
    ax.set_xlabel("Изменение оценки спама, п. п.")
    ax.spines[["top", "right"]].set_visible(False)


fig.tight_layout()
plt.show()
