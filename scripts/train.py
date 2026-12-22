"""Train both classifiers and export compact inference weights and untouched holdout results."""
import json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

def main():
    X, y = load_digits(return_X_y=True)
    idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=.25, random_state=SEED, stratify=y)
    X = X / 16
    models = {
      "linear": LogisticRegression(C=1, max_iter=1000, random_state=SEED),
      "neural": MLPClassifier(hidden_layer_sizes=(32,), activation="relu", solver="lbfgs", alpha=.01, max_iter=800, random_state=SEED),
    }
    result = {"seed": SEED, "trainCount": len(idx_train), "testCount": len(idx_test), "models": {}, "samples": []}
    W = {}
    probs = {}
    for key, clf in models.items():
        clf.fit(X[idx_train], y[idx_train])
        p = clf.predict_proba(X[idx_test])
        probs[key] = p
        pred = p.argmax(axis=1)
        result["models"][key] = {"accuracy": float(accuracy_score(y[idx_test],pred)), "macroF1": float(f1_score(y[idx_test],pred,average="macro")), "logLoss": float(log_loss(y[idx_test],p)), "confusion": confusion_matrix(y[idx_test],pred,labels=range(10)).tolist()}
        if key == "linear": layers = [(clf.coef_.T,clf.intercept_)]
        else: layers = list(zip(clf.coefs_,clf.intercepts_))
        W[key] = [{"w": np.round(w,10).tolist(),"b":np.round(b,10).tolist()} for w,b in layers]
    for row, index in enumerate(idx_test):
        result["samples"].append({"id":int(index),"label":int(y[index]),"pixels":(X[index]*16).astype(int).tolist(),"linear":np.round(probs["linear"][row],10).tolist(),"neural":np.round(probs["neural"][row],10).tolist()})
    for name,data in [("model",W),("evaluation",result)]:
        (ROOT/"assets"/f"{name}.json").write_text(json.dumps(data,separators=(",",":"))+"\n")
    print(json.dumps({"train":len(idx_train),"test":len(idx_test),"results":result["models"]},indent=2))
if __name__ == "__main__": main()
