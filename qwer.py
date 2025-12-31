#가장 중요한 코드(성능좋음 모델 두개로 낙상자 비낙상자 판별하는 이미지)
import os
import sys
import json
from pathlib import Path
import cv2
import torch
import numpy as np

# ====== 경로 세팅 ======
WEIGHTS_DET1 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\epoch_079.pt"  # 1번 모델(0~6)
WEIGHTS_DET2 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\eureka_p2_pretrain2\weights\best.pt"  # 2번 모델(2클래스: nonfall/fall)
IMG_PATH     = r"C:\Users\user\OneDrive\Desktop\eureka\testimage.jpg"
OUT_DIR      = r"C:\Users\user\OneDrive\Desktop\eureka\detect_results\results_all"

# 임계값(필요 시 조절)
DET1_CONF_THR = 0.25   # 1번 모델 conf
DET1_IOU_THR  = 0.45
DET2_CONF_THR = 0.25   # 2번 모델 기본 conf
DET2_IOU_THR  = 0.45
FALL_CONF_THR = 0.70   # 낙상자로 최종 판정할 최소 conf (2번 모델 결과 기준)

# YOLOv7 리포 폴더
Y7_DIR = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7"
sys.path.append(Y7_DIR)

# ====== YOLOv7 유틸 ======
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords, check_img_size
from utils.torch_utils import select_device
try:
    from utils.datasets import letterbox
except Exception:
    from utils.augmentations import letterbox

CLS2_NAMES = ['nonfall', 'fall']  # 2번 모델 클래스(id 0,1)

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

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    crops_dir = os.path.join(OUT_DIR, "crops", "person")
    os.makedirs(crops_dir, exist_ok=True)

    device = select_device('0' if torch.cuda.is_available() else 'cpu')

    # 1) 1번 YOLOv7 로드
    model1 = attempt_load(WEIGHTS_DET1, map_location=device)
    model1.eval()
    stride1 = int(model1.stride.max()) if hasattr(model1, 'stride') else 32
    imgsz1 = check_img_size(640, s=stride1)

    # 2) 2번 YOLOv7 로드
    model2 = attempt_load(WEIGHTS_DET2, map_location=device)
    model2.eval()
    stride2 = int(model2.stride.max()) if hasattr(model2, 'stride') else 32
    imgsz2 = check_img_size(640, s=stride2)

    # 3) 이미지 읽기
    assert os.path.isfile(IMG_PATH), f"이미지 없음: {IMG_PATH}"
    bgr = cv2.imread(IMG_PATH)
    assert bgr is not None, f"이미지 로드 실패: {IMG_PATH}"
    out_img = bgr.copy()
    H, W = bgr.shape[:2]

    # 4) 1번 모델: 전체 프레임 탐지 → person만 수집
    img1 = prep_img_for_yolo(bgr, imgsz1, stride1).to(device)
    with torch.no_grad():
        pred1 = model1(img1, augment=False)[0]
    det1 = non_max_suppression(pred1, conf_thres=DET1_CONF_THR, iou_thres=DET1_IOU_THR, classes=None, agnostic=False)[0]

    person_boxes = []
    if det1 is not None and len(det1):
        det1[:, :4] = scale_coords(img1.shape[2:], det1[:, :4], bgr.shape).round()
        for *xyxy, conf, cls in det1.tolist():
            if int(cls) == 0:  # person
                person_boxes.append((xyxy, conf))

    results = []
    fall_count = 0

    # 5) 모든 person 박스에 대해 2번 모델로 상태 판정
    for idx, (xyxy, conf_person) in enumerate(person_boxes):
        x1, y1, x2, y2 = map(int, xyxy)
        x1, y1 = max(0,x1), max(0,y1)
        x2, y2 = min(W-1,x2), min(H-1,y2)
        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop_path = os.path.join(crops_dir, f"person_{idx:03d}.jpg")
        cv2.imwrite(crop_path, crop)

        # 2번 모델: 이 ROI에서의 검출
        img2 = prep_img_for_yolo(crop, imgsz2, stride2).to(device)
        with torch.no_grad():
            pred2 = model2(img2, augment=False)[0]
        det2 = non_max_suppression(pred2, conf_thres=DET2_CONF_THR, iou_thres=DET2_IOU_THR, classes=None, agnostic=False)[0]

        state = "unknown"
        state_conf = None

        if det2 is not None and len(det2):
            # 좌표를 crop 기준에서 다시 환산(시각화엔 person 박스만 쓰므로 여기선 필요 X지만, 혹시 디버그용)
            det2[:, :4] = scale_coords(img2.shape[2:], det2[:, :4], crop.shape).round()

            # ── 핵심: 이 ROI 안에서 'fall'이 하나라도 FALL_CONF_THR 이상이면 낙상자로 판정
            fall_conf_max = None
            nonfall_conf_max = None
            for *cxyxy, cconf, ccls in det2.tolist():
                ccls = int(ccls)
                if ccls == 1:  # fall
                    if (fall_conf_max is None) or (cconf > fall_conf_max):
                        fall_conf_max = cconf
                elif ccls == 0:  # nonfall
                    if (nonfall_conf_max is None) or (cconf > nonfall_conf_max):
                        nonfall_conf_max = cconf

            if fall_conf_max is not None and fall_conf_max >= FALL_CONF_THR:
                state = "fall"
                state_conf = fall_conf_max
            elif nonfall_conf_max is not None:
                state = "nonfall"
                state_conf = nonfall_conf_max
            else:
                state = "unknown"
                state_conf = None

        # 시각화(원본에는 person 박스에 상태만 표시)
        color = (0,0,255) if state == "fall" else ((0,255,0) if state == "nonfall" else (180,180,180))
        txt = f"{state}{'' if state_conf is None else f' {state_conf:.2f}'} | det{conf_person:.2f}"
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

    # 저장
    out_img_path = os.path.join(OUT_DIR, "out_testimage.jpg")
    cv2.imwrite(out_img_path, out_img)
    summary_path = os.path.join(OUT_DIR, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "image": IMG_PATH,
            "num_person": len(person_boxes),
            "num_fall": fall_count,
            "results": results
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[✅ 완료] 시각화: {out_img_path}")
    print(f"[✅ 완료] 요약 JSON: {summary_path}")
    print(f"[i] person 수={len(person_boxes)}, fall 수={fall_count}")
    for r in results:
        print(f" - person={r['person_box_xyxy']} det={r['person_det_conf']:.2f}  state={r['state']} conf={r['state_conf']}")

if __name__ == "__main__":
    main()
