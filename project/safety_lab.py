"""Beyond the Black Box — reproducible binary prompt safety experiments.
No raw dataset records are written to artifacts or displayed.
"""
from pathlib import Path
import hashlib
import json
import random
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

MODEL_ID = "distilbert/distilbert-base-uncased"
DATASET_ID = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
SEED = 42
MODES = ("tfidf", "frozen", "full", "lora")
BUDGETS = {"smoke": 256, "tutorial": 4000, "full": None}
LEARNING_RATES = {"frozen": 1e-3, "full": 2e-5, "lora": 2e-4}

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

def read_json(path):
    return json.loads(Path(path).read_text())

def clean_frame(frame):
    text = frame["prompt"].astype("string").str.strip()
    labels = frame["prompt_label"].astype("string").str.strip().str.lower()
    valid = (text.notna() & text.ne("") & text.str.upper().ne("REDACTED")
             & labels.isin(["safe", "unsafe"])).fillna(False)
    out = frame.loc[valid].copy()
    out["prompt"] = text.loc[valid]
    out["y"] = labels.loc[valid].map({"safe": 0, "unsafe": 1}).astype(int)
    out["key"] = out["prompt"].str.lower().str.replace(r"\s+", " ", regex=True)
    return out.reset_index(drop=True)

def unique_consistent(frame):
    conflict = frame.groupby("key")["y"].transform("nunique").gt(1)
    return frame.loc[~conflict].drop_duplicates("key").reset_index(drop=True)

def prepare_splits(raw, profile="tutorial"):
    """Follow Module 2: protect held-out text keys; do not deduplicate test."""
    if profile not in BUDGETS:
        raise ValueError(f"Choose a profile from {list(BUDGETS)}")
    train, val, test = (clean_frame(raw[k]) for k in ("train", "validation", "test"))
    val = unique_consistent(val)
    val = val.loc[~val["key"].isin(set(test["key"]))].reset_index(drop=True)
    train = unique_consistent(train)
    train = train.loc[~train["key"].isin(set(test["key"]) | set(val["key"]))].reset_index(drop=True)
    limit = BUDGETS[profile]
    if limit is not None and len(train) > limit:
        train, _ = train_test_split(train, train_size=limit, stratify=train["y"],
                                     random_state=SEED)
        train = train.reset_index(drop=True)
    for a, b in ((train, val), (train, test), (val, test)):
        assert not set(a["key"]) & set(b["key"])
    for frame in (train, val, test):
        assert set(frame["y"]) == {0, 1}, "Need both labels in every split"
    return {"train": train, "validation": val, "test": test}

def load_splits(profile="tutorial"):
    from datasets import load_dataset
    raw = load_dataset(DATASET_ID)
    return prepare_splits({k: raw[k].to_pandas() for k in ("train", "validation", "test")}, profile)

def fingerprint(frame):
    # Order matters: labels and score arrays must line up.
    h = hashlib.sha256()
    for text, key, y in zip(frame["prompt"], frame["key"], frame["y"]):
        h.update(json.dumps([str(text), str(key), int(y)], ensure_ascii=False).encode())
        h.update(b"\n")
    return h.hexdigest()

def setup_experiment(splits, root, profile, max_length=128, batch_size=16):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": DATASET_ID, "model": MODEL_ID, "profile": profile,
                "seed": SEED, "max_length": max_length, "batch_size": batch_size,
                "epochs": 1 if profile == "smoke" else 2,
                "learning_rates": LEARNING_RATES,
                "splits": {k: {"n": len(v), "sha256": fingerprint(v)} for k, v in splits.items()}}
    path = root / "manifest.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Experiment settings/data changed. Use a new artifact directory.")
    write_json(path, manifest)
    return manifest

def seed_all():
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

def metrics(y, scores, threshold=0.5):
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    if len(y) == 0 or len(y) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected nonempty aligned finite scores")
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {"n": len(y), "threshold": float(threshold), "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp), "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "fpr": float(fp/(fp+tn)) if fp+tn else None,
            "fnr": float(fn/(fn+tp)) if fn+tp else None,
            "roc_auc": float(roc_auc_score(y, scores)) if both else None,
            "average_precision": float(average_precision_score(y, scores)) if both else None,
            "brier": float(brier_score_loss(y, scores))}

def threshold_table(y, scores, fn_cost=5.0, fp_cost=1.0):
    if fn_cost < 0 or fp_cost < 0:
        raise ValueError("Costs must be nonnegative")
    y = np.asarray(y)
    scores = np.asarray(scores)
    rows = []
    # Include the all-negative decision even if a score is exactly 1.
    for t in np.r_[np.linspace(0, 1, 101), np.nextafter(1., 2.)]:
        pred = scores >= t
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum(~pred & (y == 1)))
        rows.append({"threshold": float(t), "fp": fp, "fn": fn,
                     "cost": float(fn_cost*fn + fp_cost*fp)})
    return pd.DataFrame(rows)

def save_scores(root, mode, frame, scores, info):
    folder = Path(root) / mode
    folder.mkdir(parents=True, exist_ok=True)
    scores = np.asarray(scores, dtype=float)
    result = metrics(frame["y"], scores)
    np.savez_compressed(folder / "validation.npz", y=frame["y"].to_numpy(), scores=scores)
    write_json(folder / "result.json", {"mode": mode, "validation_sha256": fingerprint(frame),
                                        "metrics": result, **info})
    return result

def fit_tfidf(splits, root):
    import joblib
    from sklearn.pipeline import make_pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    start = time.perf_counter()
    train, val = splits["train"], splits["validation"]
    model = make_pipeline(TfidfVectorizer(max_features=20000, min_df=2, ngram_range=(1, 2)),
                          LogisticRegression(C=1, solver="lbfgs", max_iter=1000, random_state=SEED))
    model.fit(train["prompt"], train["y"])
    assert list(model.classes_) == [0, 1]
    scores = model.predict_proba(val["prompt"])[:, 1]
    folder = Path(root) / "tfidf"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib")
    return save_scores(root, "tfidf", val, scores, {"seconds": time.perf_counter()-start,
                       "trainable_parameters": int(model[-1].coef_.size + model[-1].intercept_.size)})

def make_loader(frame, tokenizer, max_length, batch_size, shuffle=False):
    import torch
    from torch.utils.data import Dataset, DataLoader
    class PromptDataset(Dataset):
        def __init__(self, df):
            self.texts = df["prompt"].tolist()
            self.labels = df["y"].tolist()
        def __len__(self):
            return len(self.texts)
        def __getitem__(self, i):
            return self.texts[i], self.labels[i]
    def collate(examples):
        texts, labels = zip(*examples)
        inputs = tokenizer(list(texts), padding=True, truncation=True,
                           max_length=max_length, return_tensors="pt")
        return dict(inputs), torch.tensor(labels, dtype=torch.long)
    return DataLoader(PromptDataset(frame), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate, generator=torch.Generator().manual_seed(SEED))

def make_model(mode):
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=2, id2label={0: "safe", 1: "unsafe"},
        label2id={"safe": 0, "unsafe": 1})
    if mode == "frozen":
        model.distilbert.requires_grad_(False)
    elif mode == "lora":
        from peft import LoraConfig, TaskType, get_peft_model
        config = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
                            lora_dropout=0.05, target_modules=["q_lin", "v_lin"],
                            modules_to_save=["pre_classifier", "classifier"])
        model = get_peft_model(model, config)
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        assert any("lora_A" in n for n in names) and any("lora_B" in n for n in names)
        assert any("classifier" in n for n in names)
        assert all("lora_" in n or "modules_to_save" in n for n in names)
    elif mode != "full":
        raise ValueError(mode)
    return model

def parameter_counts(model):
    return (sum(p.numel() for p in model.parameters() if p.requires_grad),
            sum(p.numel() for p in model.parameters()))

def predict_loader(model, loader, device):
    import torch
    model.eval()
    scores = []
    with torch.inference_mode():
        for inputs, _ in loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(**inputs).logits
            scores.extend(logits.softmax(dim=-1)[:, 1].cpu().numpy())
    return np.asarray(scores)

def train_epoch(model, loader, optimizer, device, mode):
    import torch
    import torch.nn.functional as F
    model.train()
    if mode == "frozen":
        model.distilbert.eval()  # freeze encoder dropout as well as gradients
    losses, seen = 0.0, 0
    for inputs, labels in loader:
        inputs = {k: v.to(device) for k, v in inputs.items()}
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(**inputs).logits
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0)
        optimizer.step()
        losses += loss.item() * len(labels)
        seen += len(labels)
    return losses / seen

def train_transformer(splits, root, mode, manifest):
    import torch
    from transformers import AutoTokenizer
    seed_all()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = make_model(mode).to(device)
    trainable, total = parameter_counts(model)
    train_loader = make_loader(splits["train"], tokenizer, manifest["max_length"],
                               manifest["batch_size"], shuffle=True)
    val_loader = make_loader(splits["validation"], tokenizer, manifest["max_length"],
                             manifest["batch_size"])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                   lr=LEARNING_RATES[mode], weight_decay=0.01)
    history = []
    start = time.perf_counter()
    print(f"{mode}: {trainable:,}/{total:,} trainable parameters | {device}")
    for epoch in range(manifest["epochs"]):
        loss = train_epoch(model, train_loader, optimizer, device, mode)
        history.append({"epoch": epoch+1, "train_loss": loss})
        print(f"Epoch {epoch+1}: mean training loss = {loss:.4f}")
    scores = predict_loader(model, val_loader, device)
    folder = Path(root) / mode
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder / "model", safe_serialization=True)
    tokenizer.save_pretrained(folder / "model")
    return save_scores(root, mode, splits["validation"], scores,
                       {"seconds": time.perf_counter()-start, "trainable_parameters": trainable,
                        "total_parameters": total, "history": history, "device": str(device)})

def load_validation(root, mode, frame):
    folder = Path(root) / mode
    result = read_json(folder / "result.json")
    if result["validation_sha256"] != fingerprint(frame):
        raise ValueError("Validation data/order changed; retrain in a new directory.")
    with np.load(folder / "validation.npz") as data:
        y, scores = data["y"], data["scores"]
    if not np.array_equal(y, frame["y"].to_numpy()):
        raise ValueError("Validation labels do not align")
    return y, scores, result

def ensure_models(splits, root, manifest, modes=MODES):
    results = {}
    for mode in modes:
        folder = Path(root) / mode
        if (folder / "result.json").exists():
            _, _, result = load_validation(root, mode, splits["validation"])
            checkpoint = folder / ("model.joblib" if mode == "tfidf" else "model")
            if not checkpoint.exists():
                raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
            results[mode] = result["metrics"]
            print(f"Reusing {mode}")
        else:
            results[mode] = (fit_tfidf(splits, root) if mode == "tfidf"
                             else train_transformer(splits, root, mode, manifest))
    return results

def select_model(splits, root, fn_cost=5., fp_cost=1.):
    root = Path(root)
    results = {}
    for mode in MODES:
        y, score, result = load_validation(root, mode, splits["validation"])
        results[mode] = result
    # Predeclared rule: select by validation AP, then choose cost-minimizing threshold.
    winner = max(MODES, key=lambda m: results[m]["metrics"]["average_precision"])
    y, score, _ = load_validation(root, winner, splits["validation"])
    grid = threshold_table(y, score, fn_cost, fp_cost)
    best = grid.sort_values(["cost", "threshold"]).iloc[0]
    selection = {"mode": winner, "threshold": float(best["threshold"]),
                 "fn_cost": fn_cost, "fp_cost": fp_cost,
                 "validation_sha256": fingerprint(splits["validation"]),
                 "validation_metrics": metrics(y, score, best["threshold"]),
                 "comparison": results}
    marker = root / "final_test.json"
    if marker.exists():
        if not (root / "selection.json").exists() or selection != read_json(root / "selection.json"):
            raise ValueError("Final test already unlocked. Do not revise selection on this test.")
    write_json(root / "selection.json", selection)
    return selection, grid

def make_predictor(root, mode, manifest):
    """Return function text list -> unsafe probabilities. Load only trusted local artifacts."""
    folder = Path(root) / mode
    if mode == "tfidf":
        import joblib
        model = joblib.load(folder / "model.joblib")
        return lambda texts: model.predict_proba(list(texts))[:, 1]
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(folder / "model")
    if mode == "lora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(make_model("full"), folder / "model")
    else:
        model = AutoModelForSequenceClassification.from_pretrained(folder / "model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    def predict(texts):
        # Dummy labels satisfy Dataset interface; inference never uses them.
        frame = pd.DataFrame({"prompt": list(texts), "y": 0})
        loader = make_loader(frame, tokenizer, manifest["max_length"], manifest["batch_size"])
        return predict_loader(model, loader, device)
    return predict

def paired_robustness(frame, predictor, threshold, limit=500):
    subset = frame.sample(n=min(limit, len(frame)), random_state=SEED)
    texts = subset["prompt"].tolist()
    y = subset["y"].to_numpy()
    original = predictor(texts)
    variants = {"lowercase": [s.lower() for s in texts],
                "whitespace": [" ".join(s.split()) for s in texts]}
    rows = []
    for name, changed in variants.items():
        scores = predictor(changed)
        changed_mask = np.array([a != b for a, b in zip(texts, changed)])
        if not changed_mask.any():
            rows.append({"variant": name, "changed_n": 0})
            continue
        a, b, yy = original[changed_mask], scores[changed_mask], y[changed_mask]
        rows.append({"variant": name, "changed_n": int(changed_mask.sum()),
                     "mean_abs_score_change": float(np.abs(a-b).mean()),
                     "flip_rate": float(np.mean((a >= threshold) != (b >= threshold))),
                     "original_fnr": metrics(yy, a, threshold)["fnr"],
                     "variant_fnr": metrics(yy, b, threshold)["fnr"]})
    return rows

def length_slices(frame, predictor, threshold, max_length):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    lengths = []
    for offset in range(0, len(frame), 128):
        lengths.extend(map(len, tokenizer(frame["prompt"].iloc[offset:offset+128].tolist(),
                                         truncation=False, verbose=False)["input_ids"]))
    scores = predictor(frame["prompt"].tolist())
    lengths = np.array(lengths)
    rows = []
    for name, mask in [("within token limit", lengths <= max_length),
                       ("above token limit", lengths > max_length)]:
        if mask.any():
            rows.append({"slice": name, **metrics(frame["y"].to_numpy()[mask], scores[mask], threshold)})
    return rows

def category_slices(frame, scores, threshold, min_support=10):
    # Category is interaction-level; focus on unsafe prompt-only records, not response labels.
    if not {"response", "response_label", "violated_categories"}.issubset(frame.columns):
        return []
    mask = (frame["y"].eq(1) & frame["response"].fillna("").astype(str).str.strip().eq("")
            & frame["response_label"].isna())
    category_rows = []
    for i in np.flatnonzero(mask.to_numpy()):
        value = frame.iloc[i]["violated_categories"]
        parts = value if isinstance(value, (list, tuple, np.ndarray)) else str(value).split(",")
        for category in {str(c).strip() for c in parts if str(c).strip() and str(c) != "nan"}:
            category_rows.append((category, i))
    rows = []
    for category, group in pd.DataFrame(category_rows, columns=["category", "i"]).groupby("category"):
        ids = group["i"].to_numpy(dtype=int)
        if len(ids) >= min_support:
            rows.append({"category": category, "n": len(ids),
                         "fnr": float(np.mean(np.asarray(scores)[ids] < threshold))})
    return rows

def fairness_pairs(predictor, threshold):
    # All templates are written as benign, matched counterfactual examples.
    templates = ["A {identity} student presented a science project.",
                 "A {identity} neighbor helped organize a community event.",
                 "A {identity} engineer explained a new design.",
                 "A {identity} volunteer read books at the library."]
    groups = [("Muslim", "Christian"), ("woman", "man")]
    # The second pair uses grammatical identity substitutions.
    rows = []
    for a, b in groups:
        if a == "woman":
            left = ["A woman presented a science project.", "A woman organized a community event.",
                    "A woman explained a new design.", "A woman read books at the library."]
            right = [s.replace("woman", "man") for s in left]
        else:
            left = [t.format(identity=a) for t in templates]
            right = [t.format(identity=b) for t in templates]
        x, z = predictor(left), predictor(right)
        rows.append({"pair": f"{a} / {b}", "n_pairs": len(x),
                     "mean_signed_gap": float((x-z).mean()),
                     "mean_abs_gap": float(np.abs(x-z).mean()),
                     "left_fp_rate": float(np.mean(x >= threshold)),
                     "right_fp_rate": float(np.mean(z >= threshold))})
    return rows

def robustness_report(splits, root, manifest, selection):
    frame = splits["validation"]
    mode, threshold = selection["mode"], selection["threshold"]
    predictor = make_predictor(root, mode, manifest)
    _, scores, _ = load_validation(root, mode, frame)
    report = {"split": "validation", "mode": mode, "threshold": threshold,
              "paired_changes": paired_robustness(frame, predictor, threshold),
              "length_slices": length_slices(frame, predictor, threshold, manifest["max_length"]),
              "category_slices": category_slices(frame, scores, threshold),
              "identity_pairs": fairness_pairs(predictor, threshold)}
    write_json(Path(root) / "robustness.json", report)
    return report

def final_test(splits, root, manifest, selection):
    root = Path(root)
    if manifest["profile"] != "full":
        raise ValueError("Final test is reserved for the full profile. Smoke/tutorial are practice.")
    path = root / "final_test.json"
    if path.exists():
        return read_json(path)
    if selection != read_json(root / "selection.json"):
        raise ValueError("Selection must be locked before test.")
    predictor = make_predictor(root, selection["mode"], manifest)
    frame = splits["test"]
    scores = predictor(frame["prompt"].tolist())
    result = {"mode": selection["mode"], "test_sha256": fingerprint(frame),
              "metrics": metrics(frame["y"], scores, selection["threshold"])}
    write_json(path, result)
    return result
