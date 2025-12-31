#믿어 이게 내가 모델 두개로 정확도 평가하는 코드야 10/14일 생성 이건 test데이터셋만 사용
# evaluate_two_stage.py
# evaluate_two_stage_test_timed.py
# test 데이터셋만 사용 + 시간 측정 포함 (전체 / 이미지당 / 객체당)

import os, sys, glob, csv, math, time
from pathlib import Path
import numpy as np
import cv2
import torch

# YOLOv7 루트
sys.path.insert(0, r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7")

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression, scale_coords
from utils.torch_utils import select_device

# ===== 경로 =====
IMG_DIR = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\forkdata2\test\images"
LBL_DIR = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\forkdata2\test\labels"

W1 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\epoch_079.pt"  # 사람 검출
W2 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\runs\train\exp\weights\best.pt"  # 낙상/비낙상

OUT_DIR = Path(r"C:\Users\user\OneDrive\Desktop\eureka\1014folder_test_timed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ===== 하이퍼파라미터 =====
IMGSZ = 640
CONF_DET, IOU_DET = 0.25, 0.45
CONF_CLS, IOU_CLS = 0.25, 0.45
IOU_MATCH = 0.30
FP16 = True

# 클래스 통일: 0=fall, 1=normal
CLS2_NAMES = {0: "fall", 1: "normal"}

# =========================
# 유틸 함수
# =========================
def load_model(weights, device, fp16=True):
    m = attempt_load(weights, map_location=device)
    m.eval()
    if fp16 and device.type != "cpu":
        m.half()
    return m

@torch.no_grad()
def infer_yolo(model, im_bgr, device, conf, iou, classes=None, imgsz=640):
    stride = int(model.stride.max())
    im = letterbox(im_bgr, imgsz, stride=stride, auto=True)[0]
    im = im[:, :, ::-1].transpose(2, 0, 1)
    im = np.ascontiguousarray(im)
    im = torch.from_numpy(im).to(device)
    im = im.half() if (device.type != "cpu" and FP16) else im.float()
    im /= 255.0
    if im.ndimension() == 3:
        im = im.unsqueeze(0)

    pred = model(im)[0]
    pred = non_max_suppression(pred, conf, iou, classes=classes, agnostic=False)
    det = pred[0]

    if det is None or len(det) == 0:
        return np.empty((0, 6), dtype=np.float32)

    det[:, :4] = scale_coords(im.shape[2:], det[:, :4], im_bgr.shape).round()
    return det.cpu().numpy()  # [x1,y1,x2,y2,conf,cls]

def read_label(path):
    if not Path(path).exists():
        return np.empty((0, 5), dtype=np.float32)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 5:
                continue
            c, xc, yc, w, h = p[:5]
            rows.append([int(float(c)), float(xc), float(yc), float(w), float(h)])
    return np.array(rows, dtype=np.float32)

def yolo_to_xyxy(lbls, W, H):
    out = []
    for c, xc, yc, w, h in lbls:
        bw = w * W
        bh = h * H
        x1 = xc * W - bw / 2
        y1 = yc * H - bh / 2
        x2 = x1 + bw
        y2 = y1 + bh
        out.append([x1, y1, x2, y2, int(c)])
    return np.array(out, dtype=np.float32)

def box_iou_xyxy(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)

    ious = np.zeros((len(a), len(b)), dtype=np.float32)
    for i in range(len(a)):
        xx1 = np.maximum(a[i, 0], b[:, 0])
        yy1 = np.maximum(a[i, 1], b[:, 1])
        xx2 = np.minimum(a[i, 2], b[:, 2])
        yy2 = np.minimum(a[i, 3], b[:, 3])
        w = (xx2 - xx1).clip(0)
        h = (yy2 - yy1).clip(0)
        inter = w * h
        union = area_a[i] + area_b - inter
        ious[i] = np.where(union > 0, inter / union, 0.0)
    return ious

def classify_crop(model2, crop_bgr, device):
    det2 = infer_yolo(model2, crop_bgr, device, CONF_CLS, IOU_CLS, classes=None, imgsz=IMGSZ)
    if len(det2) == 0:
        return 1, 0.0  # normal
    j = int(np.argmax(det2[:, 4]))
    return int(det2[j, 5]), float(det2[j, 4])

# =========================
# 메인
# =========================
def main():
    device = select_device('')
    model1 = load_model(W1, device, FP16)
    model2 = load_model(W2, device, FP16)

    image_paths = sorted(glob.glob(str(Path(IMG_DIR) / "*.*")))

    total_images = 0
    object_total = 0
    cm = np.zeros((2, 2), dtype=np.int64)

    img_all_correct = 0
    img_any_correct = 0

    # ===== 시간 측정 시작 =====
    t_start_all = time.perf_counter()

    for img_path in image_paths:
        im0 = cv2.imread(img_path)
        if im0 is None:
            continue

        H, W = im0.shape[:2]
        stem = Path(img_path).stem
        lbl_path = Path(LBL_DIR) / f"{stem}.txt"

        gt = yolo_to_xyxy(read_label(lbl_path), W, H)
        det1 = infer_yolo(model1, im0, device, CONF_DET, IOU_DET, classes=[0], imgsz=IMGSZ)
        pred_boxes = det1[:, :4] if len(det1) else np.empty((0, 4), dtype=np.float32)

        total_images += 1
        if len(gt) == 0:
            continue

        img_flags = []

        if len(pred_boxes) == 0:
            for k in range(len(gt)):
                object_total += 1
                gt_cls = int(gt[k, 4])
                cm[gt_cls, 1] += 1
                img_flags.append(False)
            continue

        ious = box_iou_xyxy(gt[:, :4], pred_boxes)
        gt_used, pred_used, pairs = set(), set(), []
        idxs = np.dstack(np.unravel_index(np.argsort(-ious, axis=None), ious.shape))[0]

        for gi, pj in idxs:
            if ious[gi, pj] < IOU_MATCH:
                break
            if gi in gt_used or pj in pred_used:
                continue
            gt_used.add(gi)
            pred_used.add(pj)
            pairs.append((gi, pj))

        for gi in range(len(gt)):
            object_total += 1
            gt_cls = int(gt[gi, 4])

            if gi not in gt_used:
                cm[gt_cls, 1] += 1
                img_flags.append(False)
            else:
                pj = [p[1] for p in pairs if p[0] == gi][0]
                px1, py1, px2, py2 = map(int, pred_boxes[pj])
                crop = im0[max(0, py1):min(H, py2), max(0, px1):min(W, px2)]
                pred_cls, _ = classify_crop(model2, crop, device)
                cm[gt_cls, pred_cls] += 1
                img_flags.append(pred_cls == gt_cls)

        if img_flags:
            if all(img_flags):
                img_all_correct += 1
            if any(img_flags):
                img_any_correct += 1

    # ===== 시간 측정 종료 =====
    elapsed = time.perf_counter() - t_start_all

    acc_obj = (cm[0, 0] + cm[1, 1]) / max(1, object_total)
    acc_img_all = img_all_correct / max(1, total_images)
    acc_img_any = img_any_correct / max(1, total_images)

    print("=== TEST ONLY RESULT ===")
    print(f"Images total: {total_images}")
    print(f"Objects total: {object_total}")
    print(f"Object accuracy: {acc_obj*100:.2f}%")
    print(f"Image accuracy (ALL correct): {acc_img_all*100:.2f}%")
    print(f"Image accuracy (ANY correct): {acc_img_any*100:.2f}%")
    print("")
    print("Confusion Matrix (GT x Pred)")
    print(cm)
    print("")
    print("=== TIME MEASUREMENT ===")
    print(f"Total elapsed time: {elapsed:.2f} sec ({elapsed/60:.2f} min)")
    print(f"Avg time per image: {elapsed/max(1,total_images):.4f} sec")
    print(f"Avg time per object: {elapsed/max(1,object_total):.4f} sec")

if __name__ == "__main__":
    main()
