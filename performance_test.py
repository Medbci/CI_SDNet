import os
import glob
import csv
import random
import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
)

from modelV1 import SpectralCausalBrainNetCNN
# from brainnetcnn import BrainNetCNN

# =========================================================
# Config
# =========================================================

DEVICE = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

DATA_DIR = "/home/med_bci/ltt/abide1/FCS2/*.npy"
CSV_PATH = "/home/med_bci/ltt/abide1/CSV/all_phenotypic.csv"
SAVE_DIR = "/home/med_bci/ltt/abide1/1113path/"

N_SPLITS = 10
BATCH_SIZE = 32
SEED = 42
NUM_CLASSES = 2
D = 116

# This should match the checkpoint naming format used during training:
# f"yy3_{hr}_{fr}_causal_spectral_best_model_fold_{fold + 1}.pth"
# CKPT_TEMPLATE = "y3_{hr}_{fr}_causal_spectral_best_model_fold_{fold}.pth"  #模型完整体
#/home/med_bci/ltt/abide1/new_pth/kkiew_spec=0.1_fusion=0.4_causal_spectral_best_model_fold_1.pth
CKPT_TEMPLATE = "/home/med_bci/ltt/abide1/1113path/x_all_spec=0.4_fusion=0.5_causal_spectral_best_model_fold_{fold}.pth"
#s              all_spec%3D0.4_fusion%3D0.1_causal_spectral_best_model_fold_1.pth
# Set the hyperparameters you want to test here.
HR_LIST = [0.4]
FR_LIST = [0.1]

OUT_EACH_FOLD_CSV = "performance_causal_model_each_fold.csv"
OUT_SUMMARY_CSV = "performance_causal_model_summary.csv"


# =========================================================
# Reproducibility
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================================================
# Dataset
# =========================================================

class FCDataset(Dataset):
    def __init__(self, X, Y):
        X = np.asarray(X, dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        if x.dim() == 2:
            x = x.unsqueeze(0)  # [1, 116, 116]
        y = self.Y[idx]
        return x, y


def name_label(data_dir=DATA_DIR, csv_path=CSV_PATH):
    all_path = glob.glob(data_dir)  # keep exactly the same order as the training script
    X, labels = [], []

    label_map = {}
    with open(csv_path, mode="r", encoding="gbk") as file1:
        reader = csv.reader(file1)
        for row in reader:
            if len(row) < 5:
                continue

            raw_id = row[0]
            try:
                dx = int(row[4])
            except ValueError:
                continue

            # ABIDE label mapping: dx=2 -> 0, otherwise keep original value.
            # In your training code this produces labels 0/1.
            y = 0 if dx == 2 else dx
            label_map[raw_id] = y
            label_map["00" + raw_id] = y

    for path in all_path:
        name = os.path.basename(path).replace(".npy", "")
        if name not in label_map:
            continue

        fc = np.load(path).astype(np.float32)
        fc = np.nan_to_num(fc, nan=0.0, posinf=0.0, neginf=0.0)
        if fc.ndim == 2 and fc.shape[0] == fc.shape[1]:
            np.fill_diagonal(fc, 0.0)

        X.append(fc)
        labels.append(label_map[name])

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(labels, dtype=np.int64)

    return X, Y


# =========================================================
# Evaluation
# =========================================================

@torch.no_grad()
def evaluate_causal_model(model, loader, device, use_fusion=False):
    """
    Evaluate SpectralCausalBrainNetCNN.

    For your final test, use_fusion=False is recommended because your training
    and validation strategy evaluates the causal branch:
        logits = outputs["logits_c"]

    If use_fusion=True, logits_fusion [B, B, C] is averaged over the intervention
    dimension to obtain [B, C].
    """
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    for R, y in loader:
        R = R.float().to(device)
        y = y.long().to(device)

        outputs = model(R)

        if use_fusion:
            logits = outputs["logits_fusion"].mean(dim=1)  # [B, C]
        else:
            logits = outputs["logits_c"]                   # [B, C]

        # Keep prediction exactly consistent with the training-time evaluate() function.
        # Do not clamp logits before argmax, otherwise extreme logits may be changed.
        pred = torch.argmax(logits, dim=-1)

        # AUC requires probability scores; softmax is numerically stable in PyTorch.
        prob = F.softmax(logits, dim=-1)[:, 1]

        all_labels.extend(y.detach().cpu().numpy())
        all_preds.extend(pred.detach().cpu().numpy())
        all_probs.extend(prob.detach().cpu().numpy())

    labels = np.asarray(all_labels, dtype=np.int64)
    preds = np.asarray(all_preds, dtype=np.int64)
    probs = np.asarray(all_probs, dtype=np.float64)

    acc = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average="binary", zero_division=0)
    recall = recall_score(labels, preds, average="binary", zero_division=0)
    f1 = f1_score(labels, preds, average="binary", zero_division=0)
    bacc = balanced_accuracy_score(labels, preds)

    macro_precision = precision_score(labels, preds, average="macro", zero_division=0)
    macro_recall = recall_score(labels, preds, average="macro", zero_division=0)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)

    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = np.nan

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    label_count = np.bincount(labels, minlength=2)
    pred_count = np.bincount(preds, minlength=2)

    return {
        "ACC": acc,
        "Pre": precision,
        "Recall": recall,
        "F1": f1,
        "AUC": auc,
        "bACC": bacc,
        "Macro_Pre": macro_precision,
        "Macro_Recall": macro_recall,
        "Macro_F1": macro_f1,
        "CM": cm,
        "label_count": label_count,
        "pred_count": pred_count,
    }


def mean_std(values):
    values = np.asarray(values, dtype=np.float64)
    return np.nanmean(values), np.nanstd(values)


def fmt_mean_std(values):
    m, s = mean_std(values)
    return f"{m:.4f} ± {s:.4f}"


# =========================================================
# Main test
# =========================================================

def test_one_setting(X, Y, hr, fr, use_fusion=False):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    fold_rows = []
    metric_lists = {
        "ACC": [],
        "Pre": [],
        "Recall": [],
        "F1": [],
        "AUC": [],
        "bACC": [],
        "Macro_Pre": [],
        "Macro_Recall": [],
        "Macro_F1": [],
    }

    print("\n" + "#" * 70)
    print(f"Testing causal model: hr={fr}, fr={hr}, use_fusion={use_fusion}")
    print("#" * 70)

    for fold, (_, test_idx) in enumerate(skf.split(X, Y), start=1):
        X_test, Y_test = X[test_idx], Y[test_idx]

        test_loader = DataLoader(
            FCDataset(X_test, Y_test),
            batch_size=BATCH_SIZE,
            shuffle=False,
            drop_last=False,
        )

        ckpt_name = CKPT_TEMPLATE.format(fold=fold)
        ckpt_path = os.path.join(SAVE_DIR, ckpt_name)

        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        model = SpectralCausalBrainNetCNN(d=D, num_classes=NUM_CLASSES, keep_ratio=0.1).to(DEVICE)
        # model = BrainNetCNN(d=D, num_classes=NUM_CLASSES).to(DEVICE)
        state_dict = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(state_dict)

        metrics = evaluate_causal_model(
            model=model,
            loader=test_loader,
            device=DEVICE,
            use_fusion=use_fusion,
        )

        for key in metric_lists:
            metric_lists[key].append(metrics[key])

        cm = metrics["CM"]
        label_count = metrics["label_count"]
        pred_count = metrics["pred_count"]

        print(
            f"Fold {fold:02d} | "
            f"ACC={metrics['ACC']:.4f}, "
            f"Pre={metrics['Pre']:.4f}, "
            f"Recall={metrics['Recall']:.4f}, "
            f"F1={metrics['F1']:.4f}, "
            f"AUC={metrics['AUC']:.4f}, "
            f"bACC={metrics['bACC']:.4f}, "
            f"label_count={label_count.tolist()}, "
            f"pred_count={pred_count.tolist()}"
        )
        print(f"Confusion matrix [[TN, FP], [FN, TP]]:\n{cm}")

        fold_rows.append({
            "hr": hr,
            "fr": fr,
            "fold": fold,
            "checkpoint": ckpt_path,
            "use_fusion": use_fusion,
            "ACC": metrics["ACC"],
            "Pre": metrics["Pre"],
            "Recall": metrics["Recall"],
            "F1": metrics["F1"],
            "AUC": metrics["AUC"],
            "bACC": metrics["bACC"],
            "Macro_Pre": metrics["Macro_Pre"],
            "Macro_Recall": metrics["Macro_Recall"],
            "Macro_F1": metrics["Macro_F1"],
            "label_0": int(label_count[0]),
            "label_1": int(label_count[1]),
            "pred_0": int(pred_count[0]),
            "pred_1": int(pred_count[1]),
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1]),
        })

    print("\n" + "-" * 70)
    print(f"Summary for hr={hr}, fr={fr}")
    print(f"ACC      : {fmt_mean_std(metric_lists['ACC'])}")
    print(f"Pre      : {fmt_mean_std(metric_lists['Pre'])}")
    print(f"Recall   : {fmt_mean_std(metric_lists['Recall'])}")
    print(f"F1       : {fmt_mean_std(metric_lists['F1'])}")
    print(f"AUC      : {fmt_mean_std(metric_lists['AUC'])}")
    print(f"bACC     : {fmt_mean_std(metric_lists['bACC'])}")
    print(f"Macro-F1 : {fmt_mean_std(metric_lists['Macro_F1'])}")

    print("\nTable format:")
    print("Pre\tRecall\tF1\tAUC\tbACC")
    print(
        f"{fmt_mean_std(metric_lists['Pre'])}\t"
        f"{fmt_mean_std(metric_lists['Recall'])}\t"
        f"{fmt_mean_std(metric_lists['F1'])}\t"
        f"{fmt_mean_std(metric_lists['AUC'])}\t"
        f"{fmt_mean_std(metric_lists['bACC'])}"
    )
    print("-" * 70)

    summary_row = {
        "hr": hr,
        "fr": fr,
        "use_fusion": use_fusion,
    }
    for key, values in metric_lists.items():
        m, s = mean_std(values)
        summary_row[f"{key}_mean"] = m
        summary_row[f"{key}_std"] = s

    return fold_rows, summary_row


def save_csv(rows, path):
    if len(rows) == 0:
        return

    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(hr, fr):
    set_seed(SEED)
    print(f'spec={fr},fusion={hr}')
    X, Y = name_label(DATA_DIR, CSV_PATH)
    print("Data:", X.shape, Y.shape, "classes:", np.bincount(Y, minlength=2))

    all_fold_rows = []
    all_summary_rows = []


    fold_rows, summary_row = test_one_setting(
        X=X,
        Y=Y,
        hr=hr,
        fr=fr,
        use_fusion=False,  # final inference uses causal branch
    )
    all_fold_rows.extend(fold_rows)
    all_summary_rows.append(summary_row)




if __name__ == "__main__":

            main(hr=0.3, fr=0.5)
