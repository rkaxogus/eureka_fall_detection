# evaluate_two_stage_all.py
import os, sys, glob, csv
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

# ===== 데이터셋 루트들 =====
ROOTS = [
    r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\forkdata2\train",
    r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\forkdata2\valid",
    r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\forkdata2\test",
]

# ===== 모델 경로 =====
W1 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\epoch_079.pt"  # 사람 검출
W2 = r"C:\Users\user\OneDrive\Desktop\eureka\eureka_p\yolov7\runs\train\exp\weights\best.pt"  # 낙상/비낙상

# ===== 출력 =====
OUT_ROOT = Path(r"C:\Users\user\OneDrive\Desktop\eureka\1014folder")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# ===== 하이퍼 =====
IMGSZ = 640
CONF_DET, IOU_DET = 0.25, 0.45
CONF_CLS, IOU_CLS = 0.25, 0.45
IOU_MATCH = 0.30
FP16 = True

# 0=fall, 1=normal
CLS2_NAMES = {0: "fall", 1: "normal"}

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
    im = im.half() if (device.type!='cpu' and FP16) else im.float()
    im /= 255.0
    if im.ndimension()==3: im = im.unsqueeze(0)
    pred = model(im)[0]
    pred = non_max_suppression(pred, conf, iou, classes=classes, agnostic=False)
    det = pred[0]
    if det is None or len(det)==0: return np.empty((0,6), dtype=np.float32)
    det[:, :4] = scale_coords(im.shape[2:], det[:, :4], im_bgr.shape).round()
    return det.cpu().numpy()

def read_label(path):
    if not Path(path).exists(): return np.empty((0,5), dtype=np.float32)
    rows=[]
    with open(path,'r',encoding='utf-8') as f:
        for line in f:
            p=line.strip().split()
            if len(p)<5: continue
            c,xc,yc,w,h = p[:5]
            rows.append([int(float(c)), float(xc), float(yc), float(w), float(h)])
    return np.array(rows, dtype=np.float32)

def yolo_to_xyxy(lbls, W, H):
    out=[]
    for c,xc,yc,w,h in lbls:
        bw=w*W; bh=h*H
        x1=xc*W-bw/2; y1=yc*H-bh/2
        x2=x1+bw; y2=y1+bh
        out.append([x1,y1,x2,y2,int(c)])
    return np.array(out, dtype=np.float32)

def box_iou_xyxy(a,b):
    if len(a)==0 or len(b)==0: return np.zeros((len(a),len(b)),dtype=np.float32)
    a=a.astype(np.float32); b=b.astype(np.float32)
    area_a=(a[:,2]-a[:,0]).clip(0)*(a[:,3]-a[:,1]).clip(0)
    area_b=(b[:,2]-b[:,0]).clip(0)*(b[:,3]-b[:,1]).clip(0)
    ious=np.zeros((len(a),len(b)),dtype=np.float32)
    for i in range(len(a)):
        xx1=np.maximum(a[i,0],b[:,0]); yy1=np.maximum(a[i,1],b[:,1])
        xx2=np.minimum(a[i,2],b[:,2]); yy2=np.minimum(a[i,3],b[:,3])
        w=(xx2-xx1).clip(0); h=(yy2-yy1).clip(0)
        inter=w*h; union=area_a[i]+area_b-inter
        ious[i]=np.where(union>0, inter/union, 0.0)
    return ious

def classify_crop(model2, crop_bgr, device):
    det2 = infer_yolo(model2, crop_bgr, device, CONF_CLS, IOU_CLS, classes=None, imgsz=IMGSZ)
    if len(det2)==0: return 1, 0.0  # 미검출→normal
    j = int(np.argmax(det2[:,4]))
    return int(det2[j,5]), float(det2[j,4])

def eval_one_split(split_root, model1, model2, device):
    img_dir = Path(split_root) / "images"
    lbl_dir = Path(split_root) / "labels"
    out_dir = OUT_ROOT / Path(split_root).name
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(glob.glob(str(img_dir / "*.*")))
    total_images=0; object_total=0
    cm = np.zeros((2,2), dtype=np.int64)
    img_all_correct=0; img_any_correct=0

    csv_path = out_dir / "evaluation_detailed.csv"
    with open(csv_path,"w",newline="",encoding="utf-8") as fcsv:
        wr = csv.writer(fcsv)
        wr.writerow(["image","gt_cls","pred_cls","pred_conf","iou_match",
                     "gt_x1","gt_y1","gt_x2","gt_y2","pred_x1","pred_y1","pred_x2","pred_y2"])

        for img_path in image_paths:
            stem = Path(img_path).stem
            im0 = cv2.imread(img_path); 
            if im0 is None: continue
            H,W = im0.shape[:2]
            total_images += 1

            gt_yolo = read_label(lbl_dir / f"{stem}.txt")
            gt = yolo_to_xyxy(gt_yolo, W, H)  # [x1,y1,x2,y2,cls]
            det1 = infer_yolo(model1, im0, device, CONF_DET, IOU_DET, classes=[0], imgsz=IMGSZ)
            pred_boxes = det1[:, :4] if len(det1) else np.empty((0,4), dtype=np.float32)

            if len(gt)==0:
                # GT 없음은 평가 제외
                cv2.imwrite(str(out_dir / f"{stem}_annot.jpg"), im0)
                continue

            out = im0.copy()
            if len(pred_boxes)==0:
                for k in range(len(gt)):
                    object_total += 1
                    gt_cls=int(gt[k,4]); pred_cls, pred_conf = 1, 0.0
                    cm[gt_cls,pred_cls]+=1
                    x1,y1,x2,y2=map(int, gt[k,:4])
                    cv2.rectangle(out,(x1,y1),(x2,y2),(0,0,255),2)
                    cv2.putText(out,f"MISS GT:{CLS2_NAMES[gt_cls]}",(x1,max(10,y1-5)),
                                cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
                    wr.writerow([stem, gt_cls, pred_cls, f"{pred_conf:.4f}", 0.0,
                                 x1,y1,x2,y2,"","","",""])
                cv2.imwrite(str(out_dir / f"{stem}_annot.jpg"), out)
                continue

            ious = box_iou_xyxy(gt[:,:4], pred_boxes)
            gt_used=set(); pred_used=set(); pairs=[]
            idxs = np.dstack(np.unravel_index(np.argsort(-ious, axis=None), ious.shape))[0]
            for gi,pj in idxs:
                if ious[gi,pj] < IOU_MATCH: break
                if gi in gt_used or pj in pred_used: continue
                gt_used.add(gi); pred_used.add(pj); pairs.append((gi,pj,ious[gi,pj]))

            img_flags=[]
            for gi in range(len(gt)):
                object_total += 1
                if gi not in gt_used:
                    gt_cls = int(gt[gi,4]); pred_cls, pred_conf = 1, 0.0
                    cm[gt_cls,pred_cls]+=1; img_flags.append(False)
                    x1,y1,x2,y2=map(int, gt[gi,:4])
                    cv2.rectangle(out,(x1,y1),(x2,y2),(0,0,255),2)
                    cv2.putText(out,f"MISS GT:{CLS2_NAMES[gt_cls]}",(x1,max(10,y1-5)),
                                cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
                    wr.writerow([stem, gt_cls, pred_cls, f"{pred_conf:.4f}", 0.0,
                                 x1,y1,x2,y2,"","","",""])
                else:
                    pj = [p[1] for p in pairs if p[0]==gi][0]
                    iou_match = [p[2] for p in pairs if p[0]==gi][0]
                    px1,py1,px2,py2 = map(int, pred_boxes[pj])
                    crop = im0[max(0,py1):min(H,py2), max(0,px1):min(W,px2)]
                    pred_cls, pred_conf = classify_crop(model2, crop, device)
                    gt_cls = int(gt[gi,4])
                    cm[gt_cls,pred_cls]+=1
                    ok = (pred_cls==gt_cls); img_flags.append(ok)
                    color=(0,255,0) if ok else (0,0,255)
                    label=f"GT:{CLS2_NAMES[gt_cls]} | PR:{CLS2_NAMES.get(pred_cls,str(pred_cls))} {pred_conf:.2f}"
                    cv2.rectangle(out,(px1,py1),(px2,py2),color,2)
                    cv2.putText(out,label,(px1,max(10,py1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
                    wr.writerow([stem, gt_cls, pred_cls, f"{pred_conf:.4f}", f"{iou_match:.3f}",
                                 int(gt[gi,0]), int(gt[gi,1]), int(gt[gi,2]), int(gt[gi,3]),
                                 px1, py1, px2, py2])

            if img_flags:
                if all(img_flags): img_all_correct += 1
                if any(img_flags): img_any_correct += 1

            img_acc_path = out_dir / "image_level_accuracy.csv"
            if not img_acc_path.exists():
                with open(img_acc_path, "w", newline="", encoding="utf-8") as f_img:
                    wimg = csv.writer(f_img)
                    wimg.writerow(["image", "total_objects", "correct_objects", "accuracy"])

            correct_count = sum(img_flags) if img_flags else 0
            total_count = len(img_flags)
            accuracy = correct_count / total_count if total_count > 0 else 0.0

            with open(img_acc_path, "a", newline="", encoding="utf-8") as f_img:
                wimg = csv.writer(f_img)
                wimg.writerow([stem, total_count, correct_count, f"{accuracy:.4f}"])

            cv2.imwrite(str(out_dir / f"{stem}_annot.jpg"), out)

    obj_correct = int(cm[0,0] + cm[1,1])
    acc_obj = obj_correct / max(1, object_total)
    acc_all = img_all_correct / max(1, total_images)
    acc_any = img_any_correct / max(1, total_images)

    summary = [
        f"Split: {Path(split_root).name}",
        f"Images total: {total_images}",
        f"Objects total: {object_total}",
        f"Object accuracy: {acc_obj*100:.2f}%  ({obj_correct}/{object_total})",
        f"Image accuracy (ALL correct): {acc_all*100:.2f}%  ({img_all_correct}/{total_images})",
        f"Image accuracy (ANY correct): {acc_any*100:.2f}%  ({img_any_correct}/{total_images})",
        "",
        "Confusion Matrix (GT x Pred) rows=[fall, normal], cols=[fall, normal]",
        f"[{cm[0,0]:5d}  {cm[0,1]:5d}]  # GT=fall",
        f"[{cm[1,0]:5d}  {cm[1,1]:5d}]  # GT=normal",
    ]
    with open(OUT_ROOT / Path(split_root).name / "evaluation_summary.txt","w",encoding="utf-8") as f:
        f.write("\n".join(summary))
    print("\n".join(summary))

    return {
        "images": total_images,
        "objects": object_total,
        "obj_correct": obj_correct,
        "img_all_correct": img_all_correct,
        "img_any_correct": img_any_correct,
        "cm": cm
    }

def main():
    device = select_device('')
    model1 = load_model(W1, device, fp16=FP16)
    model2 = load_model(W2, device, fp16=FP16)

    agg = {"images":0,"objects":0,"obj_correct":0,"img_all_correct":0,"img_any_correct":0,"cm":np.zeros((2,2),dtype=np.int64)}
    for root in ROOTS:
        r = eval_one_split(root, model1, model2, device)
        for k in ["images","objects","obj_correct","img_all_correct","img_any_correct"]:
            agg[k] += r[k]
        agg["cm"] += r["cm"]

    # 전체 요약
    acc_obj = agg["obj_correct"]/max(1, agg["objects"])
    acc_all = agg["img_all_correct"]/max(1, agg["images"])
    acc_any = agg["img_any_correct"]/max(1, agg["images"])
    cm = agg["cm"]
    summary_all = [
        "=== ALL SPLITS (train+valid+test) ===",
        f"Images total: {agg['images']}",
        f"Objects total: {agg['objects']}",
        f"Object accuracy: {acc_obj*100:.2f}%  ({agg['obj_correct']}/{agg['objects']})",
        f"Image accuracy (ALL correct): {acc_all*100:.2f}%  ({agg['img_all_correct']}/{agg['images']})",
        f"Image accuracy (ANY correct): {acc_any*100:.2f}%  ({agg['img_any_correct']}/{agg['images']})",
        "",
        "Confusion Matrix (GT x Pred) rows=[fall, normal], cols=[fall, normal]",
        f"[{cm[0,0]:5d}  {cm[0,1]:5d}]  # GT=fall",
        f"[{cm[1,0]:5d}  {cm[1,1]:5d}]  # GT=normal",
    ]
    with open(OUT_ROOT / "evaluation_summary_ALL.txt","w",encoding="utf-8") as f:
        f.write("\n".join(summary_all))
    print("\n".join(summary_all))

if __name__ == "__main__":
    main()
