import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, matthews_corrcoef, accuracy_score, auc, roc_curve
from sklearn.model_selection import KFold
from model import KGCLMDA
import logging
import os

logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)

def train(args, data_info):
    logging.info("================== training KGCLMDA with 5-fold CV ====================")
    train_data = data_info[0]
    eval_data = data_info[1]
    test_data = data_info[2]
    microbe_triple_set = data_info[5]
    drug_triple_set = data_info[6]
    microbe_potential_triple_set = data_info[7]
    drug_origin_triple_set = data_info[8]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold = 1

    save_path = args.save_path
    os.makedirs(save_path, exist_ok=True)

    for train_idx, val_idx in kf.split(train_data):
        logging.info(f"Starting Fold {fold}...")
        fold_train_data = train_data[train_idx]
        fold_val_data = train_data[val_idx]

        model, optimizer, loss_func = _init_model(args, data_info)

        best_metrics = {
            "eval_auc": 0,
            "eval_aupr": 0,
            "eval_acc": 0,
            "eval_f1": 0,
            "eval_mcc": 0,
            "fpr": None,
            "tpr": None,
            "precision": None,
            "recall": None,
        }

        for step in range(args.n_epoch):
            np.random.shuffle(fold_train_data)
            start = 0
            while start < fold_train_data.shape[0]:
                labels = _get_feed_label(args, fold_train_data[start:start + args.batch_size, 2])

                scores, CL_loss = model(
                    *_get_feed_data(args, fold_train_data, microbe_triple_set, drug_triple_set, microbe_potential_triple_set, drug_origin_triple_set, start, start + args.batch_size)
                )

                loss = loss_func(scores, labels) + CL_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                start += args.batch_size

            eval_metrics = ctr_eval(args, model, fold_val_data, microbe_triple_set, drug_triple_set, microbe_potential_triple_set, drug_origin_triple_set)

            if eval_metrics[0] > best_metrics["eval_auc"]:
                best_metrics["eval_auc"] = eval_metrics[0]
                best_metrics["fpr"] = eval_metrics[5]
                best_metrics["tpr"] = eval_metrics[6]

            if eval_metrics[2] > best_metrics["eval_aupr"]:
                best_metrics["eval_aupr"] = eval_metrics[2]
                best_metrics["precision"] = eval_metrics[7]
                best_metrics["recall"] = eval_metrics[8]

            if eval_metrics[3] > best_metrics["eval_acc"]:
                best_metrics["eval_acc"] = eval_metrics[3]
            if eval_metrics[1] > best_metrics["eval_f1"]:
                best_metrics["eval_f1"] = eval_metrics[1]
            if eval_metrics[4] > best_metrics["eval_mcc"]:
                best_metrics["eval_mcc"] = eval_metrics[4]

            ctr_info = ('Fold %d Epoch %.2d    eval auc: %.4f f1: %.4f aupr: %.4f acc: %.4f mcc: %.4f    '
                        'test auc: %.4f f1: %.4f aupr: %.4f acc: %.4f mcc: %.4f')
            logging.info(ctr_info, fold, step, *eval_metrics[:5], *eval_metrics[:5])

        _save_curve_to_txt(f"{save_path}/fold_{fold}_fpr.txt", best_metrics["fpr"])
        _save_curve_to_txt(f"{save_path}/fold_{fold}_tpr.txt", best_metrics["tpr"])
        _save_curve_to_txt(f"{save_path}/fold_{fold}_precision.txt", best_metrics["precision"])
        _save_curve_to_txt(f"{save_path}/fold_{fold}_recall.txt", best_metrics["recall"])

        with open(f"{save_path}/fold_{fold}_best_metrics.txt", "w") as f:
            f.write(f"Best metrics for Fold {fold}\n")
            f.write(f"Best AUC: {best_metrics['eval_auc']:.4e}\n")
            f.write(f"Best AUPR: {best_metrics['eval_aupr']:.4e}\n")
            f.write(f"Best ACC: {best_metrics['eval_acc']:.4e}\n")
            f.write(f"Best F1: {best_metrics['eval_f1']:.4e}\n")
            f.write(f"Best MCC: {best_metrics['eval_mcc']:.4e}\n")

        fold += 1

def ctr_eval(args, model, data, microbe_triple_set, drug_triple_set, microbe_potential_triple_set, drug_origin_triple_set):
    auc_list = []
    f1_list = []
    aupr_list = []
    acc_list = []
    mcc_list = []
    fpr, tpr, precision, recall = [], [], [], []

    model.eval()
    start = 0
    while start < data.shape[0]:
        labels = data[start:start + args.batch_size, 2]
        scores, _ = model(
            *_get_feed_data(args, data, microbe_triple_set, drug_triple_set, microbe_potential_triple_set, drug_origin_triple_set, start, start + args.batch_size)
        )
        scores = scores.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()

        auc_list.append(roc_auc_score(y_true=labels, y_score=scores))

        precision_curve, recall_curve, _ = precision_recall_curve(labels, scores)
        f1_list.append(f1_score(y_true=labels, y_pred=[1 if i >= 0.5 else 0 for i in scores]))
        aupr_list.append(auc(recall_curve, precision_curve))

        predictions = [1 if i >= 0.5 else 0 for i in scores]
        acc_list.append(accuracy_score(y_true=labels, y_pred=predictions))

        mcc_list.append(matthews_corrcoef(y_true=labels, y_pred=predictions))

        fpr_curve, tpr_curve, _ = roc_curve(labels, scores)
        fpr.extend(fpr_curve)
        tpr.extend(tpr_curve)
        precision.extend(precision_curve)
        recall.extend(recall_curve)

        start += args.batch_size

    model.train()

    auc_avg = float(np.mean(auc_list))
    f1_avg = float(np.mean(f1_list))
    aupr_avg = float(np.mean(aupr_list))
    acc_avg = float(np.mean(acc_list))
    mcc_avg = float(np.mean(mcc_list))

    return auc_avg, f1_avg, aupr_avg, acc_avg, mcc_avg, fpr, tpr, precision, recall

def _save_curve_to_txt(file_path, data):
    if data is not None:
        with open(file_path, "w") as f:
            f.write(" ".join(f"{x:.4e}" for x in data) + "\n")

def _init_model(args, data_info):
    n_entity = data_info[3]
    n_relation = data_info[4]
    model = KGCLMDA(args, n_entity, n_relation)
    if args.use_cuda and torch.cuda.is_available():
        model = model.cuda()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.l2_weight,
    )
    loss_func = nn.BCELoss()
    return model, optimizer, loss_func

def _get_feed_data(args, data, microbe_triple_set, drug_triple_set, microbe_potential_triple_set, drug_origin_triple_set, start, end):
    drugs = torch.LongTensor(data[start:end, 1])
    if args.use_cuda and torch.cuda.is_available():
        drugs = drugs.cuda()
    microbes_triple = _get_triple_tensor(args, data[start:end, 0], microbe_triple_set)
    drugs_triple = _get_triple_tensor(args, data[start:end, 1], drug_triple_set)
    microbe_potential_triple = _get_triple_tensor(args, data[start:end, 0], microbe_potential_triple_set)
    drug_origin_triple = _get_triple_tensor(args, data[start:end, 1], drug_origin_triple_set)
    return [drugs, microbes_triple, drugs_triple, microbe_potential_triple, drug_origin_triple]

def _get_feed_label(args, labels):
    labels = torch.FloatTensor(labels)
    if args.use_cuda and torch.cuda.is_available():
        labels = labels.cuda()
    return labels

def _get_triple_tensor(args, objs, triple_set):
    h, r, t = [], [], []
    for i in range(args.n_layer):
        h.append(torch.LongTensor([triple_set[obj][i][0] for obj in objs]))
        r.append(torch.LongTensor([triple_set[obj][i][1] for obj in objs]))
        t.append(torch.LongTensor([triple_set[obj][i][2] for obj in objs]))
        if args.use_cuda and torch.cuda.is_available():
            h = list(map(lambda x: x.cuda(), h))
            r = list(map(lambda x: x.cuda(), r))
            t = list(map(lambda x: x.cuda(), t))
    return [h, r, t]