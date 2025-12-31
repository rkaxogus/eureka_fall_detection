#2만장 학습한 가중치로 테스트 C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\runs\train\exp\weights\fall_detec.pt 이걸로
#이거는 닉상이 0번 비낙상이 1번이라 맞다

# two_stage_infer.py
import os, sys, cv2, torch
from pathlib import Path
import numpy as np

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords, xyxy2xywh
from utils.torch_utils import select_device
from utils.datasets import letterbox


def xyxy_to_yolo(x1,y1,x2,y2,W,H):
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    xc = x1 + w/2.0
    yc = y1 + h/2.0
    return xc/W, yc/H, w/W, h/H

# ---- 설정 ----
img_path = r"C:\Users\user\OneDrive\Desktop\eureka\testimage.jpg"
w1 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\epoch_079.pt"  # 1번: 사람 검출
w2 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\runs\train\exp\weights\fall_detect.pt"  # 2번: 낙상/비낙상
imgsz = 640
conf_thres_det = 0.25
iou_thres_det = 0.45
conf_thres_cls = 0.25
iou_thres_cls = 0.45
save_path = str(Path(img_path).with_name("testimage_two_stage_result.jpg"))

# 2번 모델 클래스명(낙상=0, 비낙상=1)
cls_names2 = ['fall', 'normal']

def load_model(weights, device, fp16=True):
    model = attempt_load(weights, map_location=device)
    model.eval()
    if fp16 and device.type != 'cpu':
        model.half()
    return model

def preprocess(im, new_size=640, stride=32, device='cpu', fp16=True):
    im0 = im.copy()
    im = letterbox(im0, new_size, stride=stride, auto=True)[0]
    im = im[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    im = np.ascontiguousarray(im)
    im = torch.from_numpy(im).to(device)
    im = im.half() if fp16 and device.type != 'cpu' else im.float()
    im /= 255.0
    if im.ndimension() == 3:
        im = im.unsqueeze(0)
    return im, im0

def run():
    device = select_device('')
    fp16 = device.type != 'cpu'

    # 모델 로드
    model1 = load_model(w1, device, fp16=fp16)  # 사람 검출
    stride1 = int(model1.stride.max())

    model2 = load_model(w2, device, fp16=fp16)  # 낙상/비낙상
    stride2 = int(model2.stride.max())

    # 이미지 로드
    im0 = cv2.imread(img_path)
    assert im0 is not None, f"Image not found: {img_path}"

    # 1단계: 사람 검출
    im_det, im0_det = preprocess(im0, imgsz, stride1, device, fp16)
    with torch.no_grad():
        pred1 = model1(im_det, augment=False)[0]
    pred1 = non_max_suppression(pred1, conf_thres_det, iou_thres_det, classes=None)  # 전체 클래스에서 NMS

    h0, w0 = im0_det.shape[:2]
    det = pred1[0]
    person_boxes = []

    if det is not None and len(det):
        # 원본 좌표로 복원
        det[:, :4] = scale_coords(im_det.shape[2:], det[:, :4], im0_det.shape).round()
        # COCO 기준 class 0 = person 가정
        for *xyxy, conf, cls in det:
            if int(cls.item()) == 0:  # person
                x1, y1, x2, y2 = map(int, xyxy)
                # 안전하게 패딩
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(im0_det.shape[1]-1, x2); y2 = min(im0_det.shape[0]-1, y2)
                if x2 > x1 and y2 > y1:
                    person_boxes.append((x1, y1, x2, y2, float(conf.item())))
    else:
        print("No detections from model1.")
    
    # 2단계: 각 사람 박스에 대해 낙상/비낙상 판별
    results = []
    for (x1, y1, x2, y2, conf_p) in person_boxes:
        crop = im0[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        im_cls, _ = preprocess(crop, imgsz, stride2, device, fp16)
        with torch.no_grad():
            pred2 = model2(im_cls, augment=False)[0]
        pred2 = non_max_suppression(pred2, conf_thres_cls, iou_thres_cls, classes=None)
        det2 = pred2[0]

        # 기본값
                # 기본값: 무조건 fall/normal 중 하나로 분류
        label, score = "normal", 0.0
        if det2 is not None and len(det2):
            det2 = det2.cpu().numpy()  # [x1,y1,x2,y2,conf,cls]
            conf_fall  = np.max(det2[det2[:,5]==0, 4]) if np.any(det2[:,5]==0) else 0.0
            conf_norm  = np.max(det2[det2[:,5]==1, 4]) if np.any(det2[:,5]==1) else 0.0
            if conf_fall >= conf_norm:
                label, score = "fall", float(conf_fall)
            else:
                label, score = "normal", float(conf_norm)
        else:
            label, score = "normal", 0.0


        results.append(((x1,y1,x2,y2), label, score, conf_p))

    # 시각화
    out = im0.copy()
    for (x1,y1,x2,y2), label, score, conf_p in results:
        color = (0,0,255) if label=="fall" else (0,255,0)  # 빨강=낙상, 초록=비낙상
        cv2.rectangle(out, (x1,y1), (x2,y2), color, 2)
        txt = f"person:{conf_p:.2f} | {label}:{score:.2f}"
        cv2.putText(out, txt, (x1, max(y1-5,10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    cv2.imwrite(save_path, out)
    print(f"Saved: {save_path}")
    for (x1,y1,x2,y2), label, score, conf_p in results:
        print(f"[{x1},{y1},{x2},{y2}] person={conf_p:.2f} -> {label}({score:.2f})")
    
    # --- 좌표 반환 및 파일 저장 ---
    H, W = im0.shape[:2]
    stem = Path(img_path).stem
    out_dir = Path(save_path).parent
    out_txt = out_dir / f"{stem}.txt"    # YOLO 라벨: cls xc yc w h
    out_csv = out_dir / f"{stem}.csv"    # 상세: 클래스+xyxy+yolo+conf

    # 1) 콘솔 출력 + 2) YOLO txt 저장 + 3) CSV 저장
    yolo_lines = []
    csv_rows = []
    for (x1,y1,x2,y2), label, score, conf_p in results:
        xc, yc, w, h = xyxy_to_yolo(x1,y1,x2,y2, W,H)
        # 2번 모델 클래스 ID: cls_names2 = ['fall','normal'] 가정(0=fall, 1=normal)
        cls_id = 0 if label == 'fall' else 1

        # 콘솔 반환
        print(f"{label} (cls={cls_id}, conf={score:.4f}) | "
            f"xyxy=({x1},{y1},{x2},{y2}) | "
            f"yolo=(xc={xc:.6f}, yc={yc:.6f}, w={w:.6f}, h={h:.6f})")

        # YOLO txt 한 줄(필요하면 conf 추가 가능)
        yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        # CSV 한 줄
        csv_rows.append([stem, cls_id, label, f"{score:.4f}",
                        f"{xc:.6f}", f"{yc:.6f}", f"{w:.6f}", f"{h:.6f}",
                        x1, y1, x2, y2, f"{conf_p:.4f}"])  # conf_p는 1단계(person) 신뢰도

    # 파일 저장
    out_txt.write_text("\n".join(yolo_lines), encoding="utf-8")

    import csv
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image","cls_id","cls_name","cls_conf",
                    "xc","yc","w","h","x1","y1","x2","y2","person_conf"])
        wr.writerows(csv_rows)

    print(f"Saved labels: {out_txt}")
    print(f"Saved table : {out_csv}")


if __name__ == "__main__":
    run()
