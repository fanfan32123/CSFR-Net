# 生成水平翻转的测试图（供 flip TTA 使用）
import os
import sys
import cv2

SRC = 'data/fabric_coco_official/test'
DST = 'data/fabric_coco_official/test_flip'
os.makedirs(DST, exist_ok=True)

files = sorted(os.listdir(SRC))
n = 0
for f in files:
    ext = os.path.splitext(f)[1].lower()
    if ext not in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'):
        continue
    p = os.path.join(SRC, f)
    if not os.path.isfile(p):
        continue
    img = cv2.imread(p)
    if img is None:
        continue
    cv2.imwrite(os.path.join(DST, f), cv2.flip(img, 1))
    n += 1
    if n % 50 == 0:
        print("  %d/%d" % (n, len(files)), flush=True)
print("翻转完成：%d 张 -> %s" % (n, DST))
