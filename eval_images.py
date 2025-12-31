# -*- coding: utf-8 -*-
import os, sys, json, csv
from pathlib import Path
import cv2
import torch
import numpy as np

# ================== 경로/설정 ==================
WEIGHTS_DET1 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\epoch_079.pt"  # 1번 모델(0=person 포함)
WEIGHTS_DET2 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\eureka_p2_pretrain2\weights\best.pt"  # 2번 모델(0=nonfall,1=fall)
SAMPLE_DIR   = r"C:\Users\user\OneDrive\Desktop\eureka\Sample"
OUT_DIR      = r"C:\Users\user\OneDrive\Desktop\eureka\detect_results\results_all"  # 전체 출력 루트

# 임계값
DET1_CONF_THR = 0.25
DET1_IOU_THR  = 0.45
DET2_CONF_THR = 0.25
DET2_IOU_THR  = 0.45
FALL_CONF_THR = 0.70

# YOLOv7 repo 경로
Y7_DIR = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7"
sys.path.append(Y7_DIR)

# ================== YOLOv7 유틸 ==================
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords, check_img_size
from utils.torch_utils import select_device
try:
    from utils.datasets import letterbox
except Exception:
    from utils.augmentations import letterbox

CLS2_NAMES = ['nonfall', 'fall']

def prep_img_for_yolo(bgr_img, imgsz, stride):
    img_lb = letterbox(bgr_img, new_shape=imgsz, stride=stride, auto=True)[0]
    img_lb = img_lb[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    img_lb = np.ascontiguousarray(img_lb)
    img = torch.from_numpy(img_lb).float() / 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)
    return img

def draw_box(img, xyxy, label, color=(0,255,0), thickness=2):
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(img, (x1,y1), (x2,y2), color, thickness)
    cv2.putText(img, label, (x1, max(y1-6, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

def load_models(device):
    m1 = attempt_load(WEIGHTS_DET1, map_location=device).eval()
    s1 = int(m1.stride.max()) if hasattr(m1, 'stride') else 32
    imgsz1 = check_img_size(640, s=s1)

    m2 = attempt_load(WEIGHTS_DET2, map_location=device).eval()
    s2 = int(m2.stride.max()) if hasattr(m2, 'stride') else 32
    imgsz2 = check_img_size(640, s=s2)
    return m1, imgsz1, s1, m2, imgsz2, s2

def infer_image(img_path, out_root, model1, imgsz1, stride1, model2, imgsz2, stride2, device):
    bgr = cv2.imread(img_path)
    if bgr is None:
        return None

    H, W = bgr.shape[:2]
    out_img = bgr.copy()

    # 1) 전체 프레임에서 person 탐지
    img1 = prep_img_for_yolo(bgr, imgsz1, stride1).to(device)
    with torch.no_grad():
        pred1 = model1(img1, augment=False)[0]
    det1 = non_max_suppression(pred1, conf_thres=DET1_CONF_THR, iou_thres=DET1_IOU_THR, classes=None, agnostic=False)[0]

    person_boxes = []
    if det1 is not None and len(det1):
        det1[:, :4] = scale_coords(img1.shape[2:], det1[:, :4], bgr.shape).round()
        for *xyxy, conf, cls in det1.tolist():
            if int(cls) == 0:
                person_boxes.append((xyxy, conf))

    img_out_dir = os.path.join(out_root, "images")
    crops_dir   = os.path.join(out_root, "crops", "person")
    os.makedirs(img_out_dir, exist_ok=True)
    os.makedirs(crops_dir, exist_ok=True)

    results = []
    fall_count = 0

    for idx, (xyxy, conf_person) in enumerate(person_boxes):
        x1, y1, x2, y2 = map(int, xyxy)
        x1, y1 = max(0,x1), max(0,y1)
        x2, y2 = min(W-1,x2), min(H-1,y2)
        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop_path = os.path.join(crops_dir, f"{Path(img_path).stem}_person_{idx:03d}.jpg")
        cv2.imwrite(crop_path, crop)

        # 2) person ROI에서 fall/nonfall 판정
        img2 = prep_img_for_yolo(crop, imgsz2, stride2).to(device)
        with torch.no_grad():
            pred2 = model2(img2, augment=False)[0]
        det2 = non_max_suppression(pred2, conf_thres=DET2_CONF_THR, iou_thres=DET2_IOU_THR, classes=None, agnostic=False)[0]

        state = "unknown"
        state_conf = None

        if det2 is not None and len(det2):
            det2[:, :4] = scale_coords(img2.shape[2:], det2[:, :4], crop.shape).round()

            fall_conf_max = None
            nonfall_conf_max = None
            for *cxyxy, cconf, ccls in det2.tolist():
                ccls = int(ccls)
                if ccls == 1:
                    fall_conf_max = cconf if fall_conf_max is None or cconf > fall_conf_max else fall_conf_max
                elif ccls == 0:
                    nonfall_conf_max = cconf if nonfall_conf_max is None or cconf > nonfall_conf_max else nonfall_conf_max

            if fall_conf_max is not None and fall_conf_max >= FALL_CONF_THR:
                state, state_conf = "fall", fall_conf_max
            elif nonfall_conf_max is not None:
                state, state_conf = "nonfall", nonfall_conf_max

        color = (0,0,255) if state == "fall" else ((0,255,0) if state == "nonfall" else (180,180,180))
        txt = f"{state}{'' if state_conf is None else f' {state_conf:.2f}'} | det{float(conf_person):.2f}"
        draw_box(out_img, (x1,y1,x2,y2), txt, color=color, thickness=2)

        if state == "fall":
            fall_count += 1

        results.append({
            "person_box_xyxy": [int(x1), int(y1), int(x2), int(y2)],
            "person_det_conf": float(conf_person),
            "state": state,
            "state_conf": (None if state_conf is None else float(state_conf)),
            "crop_path": crop_path
        })

    # per-image 저장
    vis_path = os.path.join(img_out_dir, f"{Path(img_path).stem}_out.jpg")
    cv2.imwrite(vis_path, out_img)

    per_image_json = {
        "image": img_path,
        "out_image": vis_path,
        "num_person": len(person_boxes),
        "num_fall": fall_count,
        "results": results
    }
    per_json_path = os.path.join(out_root, "per_image_json", f"{Path(img_path).stem}.json")
    os.makedirs(os.path.dirname(per_json_path), exist_ok=True)
    with open(per_json_path, "w", encoding="utf-8") as f:
        json.dump(per_image_json, f, ensure_ascii=False, indent=2)

    return per_image_json

def list_images(root):
    exts = {".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"}
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if Path(fn).suffix.lower() in exts:
                paths.append(os.path.join(dirpath, fn))
    return sorted(paths)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = select_device('0' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] device={device}")

    model1, imgsz1, stride1, model2, imgsz2, stride2 = load_models(device)

    img_paths = list_images(SAMPLE_DIR)
    if not img_paths:
        print(f"[WARN] 이미지 없음: {SAMPLE_DIR}")
        return

    # 전체 요약 파일 준비
    sum_csv_path   = os.path.join(OUT_DIR, "summary_all.csv")
    sum_jsonl_path = os.path.join(OUT_DIR, "summary_all.jsonl")
    with open(sum_csv_path, "w", newline="", encoding="utf-8") as fcsv, \
         open(sum_jsonl_path, "w", encoding="utf-8") as fjl:
        w = csv.writer(fcsv)
        w.writerow(["image","out_image","num_person","num_fall"])
        total_person = 0
        total_fall   = 0

        for i, p in enumerate(img_paths, 1):
            rel = os.path.relpath(p, SAMPLE_DIR)
            print(f"[{i}/{len(img_paths)}] {rel}")
            per = infer_image(
                img_path=p,
                out_root=OUT_DIR,
                model1=model1, imgsz1=imgsz1, stride1=stride1,
                model2=model2, imgsz2=imgsz2, stride2=stride2,
                device=device
            )
            if per is None:
                print("  -> 로드 실패. 건너뜀")
                continue

            w.writerow([per["image"], per["out_image"], per["num_person"], per["num_fall"]])
            fjl.write(json.dumps(per, ensure_ascii=False) + "\n")

            total_person += per["num_person"]
            total_fall   += per["num_fall"]

    print("\n[✅ 완료] 전체 요약 CSV:", sum_csv_path)
    print("[✅ 완료] 전체 JSONL:", sum_jsonl_path)
    print(f"[i] 총 이미지={len(img_paths)}, 총 person={total_person}, 총 fall={total_fall}")

if __name__ == "__main__":
    main()
