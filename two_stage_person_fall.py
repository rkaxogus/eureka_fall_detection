#9/23에 1번 2번 모델을 활용하여 낙상/비낙상자 탐지
# two_stage_person_fall.py 맨 위에 추가
import sys, os
sys.path.insert(0, r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7")

from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.datasets import letterbox

from pathlib import Path
import cv2
import torch
import numpy as np

# ===== 경로 =====
IMG_PATH = r"C:\Users\user\OneDrive\Desktop\eureka\testimage.jpg"
WEIGHTS_DET1 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\epoch_079.pt"  # 1번: 사람 포함 멀티클래스
WEIGHTS_DET2 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\runs\train\exp\weights\best.pt"  # 2번: 낙상/비낙상
OUT_DIR = r"C:\Users\user\OneDrive\Desktop\eureka\detect_results\two_stage"
os.makedirs(OUT_DIR, exist_ok=True)

# ===== 2번 모델 클래스 맵핑(필요시 수정) =====
# 예: 0=nonfall, 1=fall 로 훈련되었다고 가정
CLS2_NAMES = {0: "nonfall", 1: "fall"}
FALL_IDS = {1}  # 낙상 클래스 id 집합

# ===== YOLOv7 유틸 =====
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.datasets import letterbox
from utils.torch_utils import select_device

def load_model(weights, device, half=True):
    m = attempt_load(weights, map_location=device)
    if half and device.type != "cpu":
        m.half()
    return m

@torch.no_grad()
def infer_one_image(model, im_bgr, device, conf=0.25, iou=0.45, classes=None, img_size=640):
    # 전처리(letterbox)
    im = letterbox(im_bgr, img_size, stride=int(model.stride.max()))[0]
    im = im[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    im = np.ascontiguousarray(im)
    im = torch.from_numpy(im).to(device)
    im = im.half() if next(model.parameters()).dtype==torch.float16 else im.float()
    im /= 255.0
    if im.ndimension() == 3:
        im = im.unsqueeze(0)

    pred = model(im)[0]
    pred = non_max_suppression(pred, conf, iou, classes=classes, agnostic=False)
    det = pred[0]
    if det is None or len(det)==0:
        return np.empty((0,6)), im.shape[2:], im_bgr.shape
    # 원본 좌표로 복원
    det[:, :4] = scale_coords(im.shape[2:], det[:, :4], im_bgr.shape).round()
    return det.cpu().numpy(), im.shape[2:], im_bgr.shape  # [x1,y1,x2,y2,conf,cls]

def xyxy_to_yolo(x1,y1,x2,y2, W,H):
    w = max(0.0, x2-x1); h = max(0.0, y2-y1)
    xc = x1 + w/2.0; yc = y1 + h/2.0
    return xc/W, yc/H, w/W, h/H

def clip_box(x1,y1,x2,y2,W,H):
    return int(max(0,min(x1,W-1))), int(max(0,min(y1,H-1))), int(max(0,min(x2,W-1))), int(max(0,min(y2,H-1)))

def draw_box(im, x1,y1,x2,y2, label, color):
    cv2.rectangle(im,(x1,y1),(x2,y2),color,2)
    ts = 0.6
    (tw,th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, ts, 2)
    cv2.rectangle(im, (x1, max(0,y1-th-6)), (x1+tw+6, y1), color, -1)
    cv2.putText(im, label, (x1+3, y1-4), cv2.FONT_HERSHEY_SIMPLEX, ts, (0,0,0), 2, cv2.LINE_AA)

def main():
    device = select_device("")
    det1 = load_model(WEIGHTS_DET1, device)
    det2 = load_model(WEIGHTS_DET2, device)

    im0 = cv2.imread(IMG_PATH)
    H, W = im0.shape[:2]
    stem = Path(IMG_PATH).stem

    # 1단계: 사람(cls=0)만 탐지
    det1_out, _, _ = infer_one_image(det1, im0, device, conf=0.25, iou=0.45, classes=[0])  # classes=[0] => person만
    rows = []  # CSV/YOLO 저장용

    for x1,y1,x2,y2,conf1,cls1 in det1_out:
        x1,y1,x2,y2 = clip_box(x1,y1,x2,y2,W,H)

        # 크롭에 여유를 약간 줌(선택)
        pad = 4
        xa, ya = max(0,x1-pad), max(0,y1-pad)
        xb, yb = min(W-1,x2+pad), min(H-1,y2+pad)
        crop = im0[ya:yb, xa:xb]
        if crop.size == 0:
            continue

        # 2단계: 낙상/비낙상
        det2_out, _, _ = infer_one_image(det2, crop, device, conf=0.25, iou=0.45, classes=None)
        if len(det2_out)==0:
            # 미검출 시 비낙상으로 보수 처리하거나 스킵. 여기선 스킵.
            continue

        # 가장 높은 conf만 채택
        j = np.argmax(det2_out[:,4])
        x1c,y1c,x2c,y2c,conf2,cls2 = det2_out[j]
        cls2 = int(cls2)
        name2 = CLS2_NAMES.get(cls2, f"cls{cls2}")
        is_fall = cls2 in FALL_IDS

        # 원본 좌표로 라벨링은 1단계 박스를 사용
        xc,yc,w,h = xyxy_to_yolo(x1,y1,x2,y2, W,H)
        color = (0,0,255) if is_fall else (0,255,0)
        draw_box(im0, x1,y1,x2,y2, f"{name2} {conf2:.2f}", color)

        rows.append({
            "image": stem,
            "cls_id": cls2,
            "cls_name": name2,
            "conf": float(conf2),
            "xc": xc, "yc": yc, "w": w, "h": h,
            "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)
        })

    # 저장
    out_img = os.path.join(OUT_DIR, f"{stem}_annot.jpg")
    cv2.imwrite(out_img, im0)

    # YOLO txt(cls xc yc w h)
    out_txt = os.path.join(OUT_DIR, f"{stem}.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r['cls_id']} {r['xc']:.6f} {r['yc']:.6f} {r['w']:.6f} {r['h']:.6f}\n")

    # CSV
    import csv
    out_csv = os.path.join(OUT_DIR, f"{stem}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["image","cls_id","cls_name","conf","xc","yc","w","h","x1","y1","x2","y2"])
        wr.writeheader()
        wr.writerows(rows)

    print("saved:", out_img)
    print("saved:", out_txt)
    print("saved:", out_csv)

if __name__ == "__main__":
    main()
