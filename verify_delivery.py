# -*- coding: utf-8 -*-
"""CSFR-Net 企业测试包交付自检（纯标准库，无需 torch / GPU）。

用法：解压后在 CSFR-Net/ 目录下执行  python verify_delivery.py
检查：8 个权重 MD5、关键文件、入口脚本语法、缓存残留、绝对路径留档统计。
退出码：0 = 全部通过；1 = 存在 FAIL（请先解决再装环境）。
"""
import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(ROOT, "fabric_dino")
fails = []
warns = []


def ok(msg):
    print("  [PASS] " + msg)


def bad(msg):
    print("  [FAIL] " + msg)
    fails.append(msg)


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def human(n):
    return "%.1f MB" % (n / 1024.0 / 1024.0)


print("=" * 68)
print("CSFR-Net 企业测试包 · 交付自检")
print("包根目录: " + ROOT)
print("=" * 68)

# 1. 关键文件
print("\n[1/5] 关键文件")
KEY_FILES = [
    "企业详细测试指南.md",
    "企业测试交付说明.md",
    "交付清单.md",
    "README.md",
    "模型与复现清单.md",
    "requirements_dino.txt",
    "requirements_yolo.txt",
    "测试样例/样例说明.md",
    "fabric_dino/MD5SUMS.txt",
    "fabric_dino/verify_install.py",
    "fabric_dino/_test_safe.py",
    "fabric_dino/scripts/infer.py",
    "fabric_dino/scripts/infer_dino.py",
    "fabric_dino/scripts/wbf_eval.py",
    "fabric_dino/scripts/refine_loc.py",
    "fabric_dino/scripts/eval_all_metrics.py",
    "fabric_dino/classes.txt",
    "fabric_dino/mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v25_coco1280.py",
]
for rel in KEY_FILES:
    p = os.path.join(ROOT, rel)
    if os.path.isfile(p):
        ok(rel)
    else:
        bad("缺失 " + rel)

# 2. 权重 MD5
print("\n[2/5] 8 个生产权重 MD5（对照 fabric_dino/MD5SUMS.txt）")
sums = os.path.join(FD, "MD5SUMS.txt")
if os.path.isfile(sums):
    entries = []
    for line in open(sums, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            entries.append((parts[0].lower(), parts[1].lstrip("*./")))
    for expect, rel in entries:
        p = os.path.join(FD, rel)
        if not os.path.isfile(p):
            bad("缺失 " + rel)
            continue
        got = md5(p)
        if got == expect:
            ok("%s  %s  %s" % (got[:12], human(os.path.getsize(p)), rel))
        else:
            bad("MD5 不符 %s（期望 %s，实测 %s）" % (rel, expect[:12], got[:12]))
    if len(entries) != 8:
        bad("MD5SUMS 条目数 %d，应为 8" % len(entries))
else:
    bad("缺失 fabric_dino/MD5SUMS.txt")

# 3. 测试样例
print("\n[3/5] 测试样例图")
sample_dir = os.path.join(ROOT, "测试样例")
imgs = [f for f in os.listdir(sample_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))] if os.path.isdir(sample_dir) else []
if len(imgs) == 8:
    ok("8 张样例图齐全")
else:
    bad("样例图数量 %d，应为 8" % len(imgs))

# 4. 入口脚本语法（compile，不执行、不产生 pycache）
print("\n[4/5] 入口脚本语法")
ENTRIES = [
    "fabric_dino/_train_safe.py",
    "fabric_dino/_test_safe.py",
    "fabric_dino/train_clean_seed.py",
    "fabric_dino/train_clean_one.py",
    "fabric_dino/scripts/infer.py",
    "fabric_dino/scripts/infer_dino.py",
    "fabric_dino/scripts/eval_all_metrics.py",
    "fabric_dino/scripts/wbf_eval.py",
    "fabric_dino/scripts/refine_loc.py",
]
for rel in ENTRIES:
    p = os.path.join(ROOT, rel)
    if not os.path.isfile(p):
        bad("缺失 " + rel)
        continue
    try:
        with open(p, encoding="utf-8") as f:
            compile(f.read(), p, "exec")
        ok(rel)
    except (SyntaxError, UnicodeDecodeError) as e:
        bad("%s 语法/编码错误: %s" % (rel, e))

# 5. 包内卫生 + 绝对路径留档统计
print("\n[5/5] 包内卫生与路径留档")
total_files = 0
total_size = 0
junk = []
abs_py = 0
abs_sh = 0
abs_re = re.compile(r"/data/|/home/|/mnt/|[A-Za-z]:[\\/]")
for base, dirs, files in os.walk(ROOT):
    for d in list(dirs):
        if d in (".git", "__pycache__"):
            junk.append(os.path.join(base, d))
    for fn in files:
        total_files += 1
        p = os.path.join(base, fn)
        try:
            total_size += os.path.getsize(p)
        except OSError:
            pass
        if fn.endswith(".pyc"):
            junk.append(p)
        if fn.endswith((".py", ".sh")):
            try:
                with open(p, encoding="utf-8", errors="ignore") as f:
                    txt = f.read()
                if abs_re.search(txt):
                    if fn.endswith(".sh"):
                        abs_sh += 1
                    else:
                        abs_py += 1
            except OSError:
                pass
if junk:
    bad("残留 %d 个缓存/版本控制项，例如 %s" % (len(junk), junk[0]))
else:
    ok("无 .git / __pycache__ / .pyc 残留")
print("  [INFO] 文件总数 %d，总体积 %.2f GB" % (total_files, total_size / 1024.0 ** 3))
print("  [INFO] 含绝对路径留档：%d 个 .sh，%d 个 .py（过程证据，不参与主链路复现）"
      % (abs_sh, abs_py))
if abs_py or abs_sh:
    warns.append("存在实验留档绝对路径，详见 README.md §7")

print("\n" + "=" * 68)
if fails:
    print("结论：FAIL（%d 项）" % len(fails))
    for f in fails:
        print("  - " + f)
    print("请勿继续安装环境，先联系交付方补包。")
    sys.exit(1)
print("结论：PASS —— 权重完整、关键文件齐全、入口脚本可编译、无缓存残留。")
print("下一步：按《企业详细测试指南.md》§2 装环境，§3 跑冒烟测试。")
if warns:
    for w in warns:
        print("提示：" + w)
print("=" * 68)
sys.exit(0)
