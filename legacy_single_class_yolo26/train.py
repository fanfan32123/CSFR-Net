#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fabric_v7 单类缺陷模型训练主脚本（YOLO26，各人本机训练版）
============================================================
数据集: 17 类人造革合成革表面缺陷, 2024x2024, 1807 张（服务器原始目录 /data/anonym1/yf/fabric/fabric_v7）
方案  : 服务器上按负责人"分包数据" -> 各人拷到自己电脑 -> 本机各训各的类 -> 回传 best.pt 统一合并

-------------------------------- 用法速查 --------------------------------
【服务器 / 有全量数据的人，做一次】
    python train.py list            --src /data/anonym1/yf/fabric/fabric_v7   # 核对 17 类
    python train.py export --owner Sm   --src /data/.../fabric_v7 --out D:/fabric_export
    python train.py export --owner Yzh  ...
    python train.py export --all-owners ...

【每人本机】
    pip install -U ultralytics
    python train.py list            --src D:/fabric_export/Sm   # 本机核对
    python train.py train --owner Sm --device 0                 # 跑自己名下全部类
    python train.py train --cls 胶带 --device 0                 # 或单跑一个类
    python train.py report                                      # 汇总本机已训类的 mAP
    python train.py collect                                     # 把 best.pt 归集到 models/<类名>.pt

【常用可选参数】
    --src 数据集目录  --out 单类数据集输出  --runs 训练输出
    --device 0        --model yolo26s.pt   --imgsz 1280  --epochs 150
    --copy            Windows 下强制复制图片（不用软链接）
    --workers N       dataloader 进程数（Windows 默认 2，Linux 默认 8）
    --resume          python train.py resume --run fabric_runs/胶带/weights/last.pt --device 0
"""
import argparse
import csv
import os
import platform
import random
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# 脚本版本：任何人改动本文件后 +1 并由负责人重发，四人对齐这个版本号再跑
SCRIPT_VERSION = "v1.0"

# ================== 统一配置区（四人必须一致，只由负责人改，改完重发）==================
# 下面到第 90 行 ALIASES 结束为止，是四个人必须保持完全相同的部分。
# 个人差异（数据路径、显卡号、imgsz 等）一律用命令行参数传，不要在这里改。

DEFAULT_SRC = os.environ.get("FABRIC_SRC") or str(SCRIPT_DIR / "fabric_v7")
DEFAULT_OUT = os.environ.get("FABRIC_OUT") or str(SCRIPT_DIR / "fabric_v7_perclass")
DEFAULT_RUNS = os.environ.get("FABRIC_RUNS") or str(SCRIPT_DIR / "fabric_runs")

MODEL = "yolo26s.pt"      # YOLO26 主模型: yolo26n/s/m/l/x.pt
IMGSZ = 1280              # 原图 2024x2024，缺陷偏小；显存不够就降到 1024 / 640
EPOCHS = 150
PATIENCE = 30
BATCH = -1                # -1 = 自动批大小
BG_RATIO = 0.15           # 单类数据集中保留的"负样本图"(无该类框)比例
SEED = 0
VAL_RATIO = 0.15          # 数据无 train/val 划分时使用
IS_WIN = platform.system() == "Windows"

# 17 类分工表
OWNERS = {
    "Sm":  ["胶带", "串气", "皱印", "压印", "黑点", "白点"],
    "Yzh": ["脏面条印", "接头", "垃圾", "纸异常"],
    "Xj":  ["横档", "重影", "污印", "破洞"],
    "Cc":  ["纸接", "布接", "表面损伤"],
}

# 中文名 -> 数据集里可能出现的命名（拼音缩写等），模糊匹配
ALIASES = {
    "胶带":   ["jiaodai", "jd", "tape"],
    "串气":   ["chuanqi", "cq"],
    "皱印":   ["zhouyin", "zy"],
    "压印":   ["yayin", "yy"],
    "黑点":   ["heidian", "hd", "blackdot"],
    "白点":   ["baidian", "bd", "whitedot"],
    "脏面条印": ["zangmiantiaoyin", "zangmiantiaowen", "zmt", "zmty", "zt"],
    "接头":   ["jietou", "jt"],
    "垃圾":   ["laji", "lj"],
    "纸异常": ["zhiyichang", "zyc"],
    "横档":   ["hengdang", "heng", "hd_bar", "cd"],
    "重影":   ["chongying", "chongyin", "cying", "cy"],
    "污印":   ["wuyin", "wy"],
    "破洞":   ["podong", "pd"],
    "纸接":   ["zhijie", "zj"],
    "布接":   ["bujie", "bj"],
    "表面损伤": ["biaomiansunshang", "bmss", "sunshang", "ss"],
}

# ==============================================================================


# ----------------------------- 数据集发现 -----------------------------
def find_data_yaml(src: Path):
    for c in list(src.glob("*.yaml")) + list(src.glob("*.yml")):
        try:
            if "names" in c.read_text(encoding="utf-8"):
                return c
        except Exception:
            continue
    return None


def parse_names_from_yaml(yaml_path: Path):
    """极简 yaml names 解析（不依赖 pyyaml）"""
    names = {}
    in_names = False
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("names:"):
            in_names = True
            rest = s.split(":", 1)[1].strip()
            if rest.startswith("[") and rest.endswith("]"):
                names = {i: n for i, n in enumerate(x.strip() for x in rest[1:-1].split(","))}
                in_names = False
            elif rest and ":" in rest and rest.split(":", 1)[0].strip().isdigit():
                k, v = rest.split(":", 1)
                names[int(k.strip())] = v.strip()  # names: 后紧跟第一项的情况
            continue
        if in_names:
            if s.startswith("- "):
                names[len(names)] = s[2:].strip()
            elif ":" in s and s[0].isdigit():
                k, v = s.split(":", 1)
                names[int(k.strip())] = v.strip()
            elif s:
                break
    return names


def _pair(img_dir: Path, lbl_dir: Path):
    pairs = []
    for img in sorted(img_dir.rglob("*")):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
            continue
        pairs.append((img, lbl_dir / (img.stem + ".txt")))
    return pairs


def discover_dataset(src: Path):
    """返回 (class_names, splits{name: [(img, lbl), ...]})，兼容三种常见布局"""
    src = Path(src)
    if not src.exists():
        sys.exit(f"[错误] 数据集目录不存在: {src}\n  本机用 --src 指定，或设环境变量 FABRIC_SRC")

    names = []
    y = find_data_yaml(src)
    if y:
        names = list(parse_names_from_yaml(y).values())
        print(f"[信息] 类别名来自 {y.name}（{len(names)} 类）")

    splits = {}
    # A) images/{train,val} + labels/{train,val}
    if (src / "images").is_dir():
        for sub in sorted((src / "images").iterdir()):
            if sub.is_dir():
                lbl_dir = src / "labels" / sub.name
                if not lbl_dir.is_dir():
                    lbl_dir = src / "labels"
                pairs = _pair(sub, lbl_dir)
                if pairs:
                    splits[sub.name] = pairs
    # B) {train,val}/images + {train,val}/labels
    if not splits:
        for sub in sorted(src.iterdir()):
            if sub.is_dir() and ((sub / "images").is_dir() or (sub / "labels").is_dir()):
                img_dir = sub / "images" if (sub / "images").is_dir() else sub
                lbl_dir = sub / "labels" if (sub / "labels").is_dir() else sub
                pairs = _pair(img_dir, lbl_dir)
                if pairs:
                    splits[sub.name] = pairs
    # C) 顶层 images + labels 平铺
    if not splits and (src / "images").is_dir() and (src / "labels").is_dir():
        pairs = _pair(src / "images", src / "labels")
        if pairs:
            splits["all"] = pairs

    if not splits:
        sys.exit(f"[错误] 在 {src} 下没找到 images/labels 结构，请检查目录布局")

    if not names:  # 兜底：按标签最大类 id 推断
        max_id = -1
        for pairs in splits.values():
            for _, lbl in pairs:
                if lbl.exists():
                    for line in lbl.read_text().splitlines():
                        p = line.split()
                        if p and p[0].isdigit():
                            max_id = max(max_id, int(p[0]))
        names = [f"class_{i}" for i in range(max_id + 1)]
        print(f"[警告] 未找到类别名定义，按标签推断出 {len(names)} 类；"
              f"请把真实类名补进脚本 ALIASES 或数据集 yaml")
    return names, splits


# ----------------------------- 类别匹配 -----------------------------
def normalize(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def match_class_id(display_name: str, names):
    targets = {normalize(display_name)} | {normalize(a) for a in ALIASES.get(display_name, [])}
    for i, n in enumerate(names):
        if normalize(n) in targets:
            return i
    for i, n in enumerate(names):
        nn = normalize(n)
        for t in targets:
            if t and (t in nn or nn in t):
                return i
    return None


def resolve_class(key: str, names):
    """返回 (展示名, 类 id)；可用中文名、拼音缩写或数据集原始类名"""
    if key in ALIASES:
        return key, match_class_id(key, names)
    for i, n in enumerate(names):
        if normalize(n) == normalize(key):
            for zh, aliases in ALIASES.items():
                if normalize(key) in {normalize(a) for a in aliases} or normalize(key) == normalize(zh):
                    return zh, i
            return n, i
    return key, None


# ----------------------------- 单类数据集构建 -----------------------------
def _link(src: Path, dst: Path, use_copy: bool):
    if dst.exists():
        return
    if use_copy:
        shutil.copy2(src, dst)
    else:
        try:
            dst.symlink_to(src.resolve())
        except OSError:  # Windows 无权限时退化为复制
            shutil.copy2(src, dst)


def prepare_single_class(display, cid, names, splits, out_root: Path,
                         use_copy=False, bg_ratio=BG_RATIO):
    out = out_root / display
    if out.exists() and (out / "data.yaml").exists():
        print(f"  [跳过] {out} 已存在（删除该目录可重建）")
        return out / "data.yaml"

    if "train" in splits and ("val" in splits or "valid" in splits):
        plan = {"train": splits["train"], "val": splits.get("val", splits.get("valid", []))}
    else:
        # 无既有划分：按"正/负样本"分层切分，保证 val 里至少有正样本
        # （小样本类若随机切，val 可能 0 个正样本，mAP 就没意义了）
        all_pairs = [p for ps in splits.values() for p in ps]

        def is_pos(pair):
            lbl = pair[1]
            if not lbl.exists():
                return False
            return any(line.split() and line.split()[0] == str(cid)
                       for line in lbl.read_text().splitlines())

        pos = [p for p in all_pairs if is_pos(p)]
        neg = [p for p in all_pairs if not is_pos(p)]
        rng = random.Random(SEED)
        rng.shuffle(pos)
        rng.shuffle(neg)
        n_val_pos = max(1, min(len(pos) - 1, int(len(pos) * VAL_RATIO))) if len(pos) > 1 else 0
        n_val_neg = int(len(neg) * VAL_RATIO)
        plan = {"train": pos[n_val_pos:] + neg[n_val_neg:],
                "val": pos[:n_val_pos] + neg[:n_val_neg]}
        print(f"  [{display}] 分层切分: 正样本 {len(pos)} (val {n_val_pos})，"
              f"其他 {len(neg)} (val {n_val_neg})")

    for split, pairs in plan.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        bg_pool, n_pos = [], 0
        for img, lbl in pairs:
            keep = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    parts = line.split()
                    if len(parts) >= 5 and parts[0] == str(cid):
                        parts[0] = "0"
                        keep.append(" ".join(parts))
            if keep:
                n_pos += 1
                _link(img, out / "images" / split / img.name, use_copy)
                (out / "labels" / split / (img.stem + ".txt")).write_text("\n".join(keep) + "\n",
                                                                          encoding="utf-8")
            else:
                bg_pool.append((img, lbl))
        rng = random.Random(SEED + 1)
        n_bg = min(int(n_pos * bg_ratio) if n_pos else min(len(bg_pool), 20), len(bg_pool))
        for img, _ in rng.sample(bg_pool, n_bg):
            _link(img, out / "images" / split / img.name, use_copy)
            (out / "labels" / split / (img.stem + ".txt")).write_text("", encoding="utf-8")
        if n_pos < 3:
            print(f"  [警告] [{display}/{split}] 正样本图仅 {n_pos} 张，mAP 不可信，"
                  f"请以人工看预测图为准")
        else:
            print(f"  [{display}/{split}] 正样本图 {n_pos}，负样本图 {n_bg}")

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names:\n  0: {display}\n", encoding="utf-8")
    return out / "data.yaml"


# ----------------------------- 训练 -----------------------------
def do_train(cls_keys, device, epochs, model_name, imgsz, src, out, runs,
             use_copy, workers):
    names, splits = discover_dataset(src)
    print(f"[信息] 共 {sum(len(v) for v in splits.values())} 张图 / {len(names)} 类")

    for key in cls_keys:
        display, cid = resolve_class(key, names)
        if cid is None:
            print(f"[错误] 类别 '{key}' 未匹配到，跳过。数据集类名: {names}")
            continue
        print(f"\n========== [{display}]  id={cid}  数据集原名={names[cid]} ==========")
        data_yaml = prepare_single_class(display, cid, names, splits, Path(out), use_copy)

        from ultralytics import YOLO
        model = YOLO(model_name)
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=BATCH,
            device=device,
            workers=workers,
            patience=PATIENCE,
            project=str(runs),
            name=display,
            exist_ok=True,
            seed=SEED,
            hsv_h=0.0,      # 革面颜色本身多样，不做色相扰动
            hsv_s=0.5,
            mosaic=1.0,
            close_mosaic=15,
            fliplr=0.5,
            flipud=0.0,
        )
        print(f"[完成] {display} -> {Path(results.save_dir)}")


def do_resume(weights: str, device):
    from ultralytics import YOLO
    YOLO(weights).train(resume=True, device=device)


# ----------------------------- 分包 / 汇总 / 收集 -----------------------------
def do_export(owner, src, out_root, bg_frac, full=False):
    """为某负责人导出"只含自己类别正样本 + 部分背景图"的数据分包"""
    names, splits = discover_dataset(src)
    zh_list = OWNERS[owner]
    ids = {}
    for zh in zh_list:
        cid = match_class_id(zh, names)
        if cid is None:
            print(f"[警告] '{zh}' 未在数据集匹配到，请核对 ALIASES")
        else:
            ids[cid] = zh
    if not ids:
        sys.exit(f"[错误] {owner} 名下没有任何类匹配成功，分包中止")

    dst = Path(out_root) / owner
    print(f"[分包] {owner} -> {dst}  类别: {list(ids.values())}")
    rng = random.Random(SEED)
    for split, pairs in splits.items():
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        bg_pool, n_pos, n_bg_keep = [], 0, 0
        for img, lbl in pairs:
            hit = False
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    p = line.split()
                    if p and p[0].isdigit() and int(p[0]) in ids:
                        hit = True
                        break
            if hit or full:
                n_pos += 1
                shutil.copy2(img, dst / "images" / split / img.name)
                if lbl.exists():  # 标签保持 17 类原样，本机再按类过滤
                    shutil.copy2(lbl, dst / "labels" / split / (img.stem + ".txt"))
                else:
                    (dst / "labels" / split / (img.stem + ".txt")).write_text("", encoding="utf-8")
            else:
                bg_pool.append((img, lbl))
        n_bg = len(bg_pool) if full else int(len(bg_pool) * bg_frac)
        for img, lbl in rng.sample(bg_pool, min(n_bg, len(bg_pool))):
            n_bg_keep += 1
            shutil.copy2(img, dst / "images" / split / img.name)
            if lbl.exists():
                shutil.copy2(lbl, dst / "labels" / split / (img.stem + ".txt"))
        print(f"  [{split}] 含目标类图 {n_pos}，背景图 {n_bg_keep}")

    yaml_lines = [f"path: {dst.resolve().as_posix()}", "train: images/train", "val: images/val",
                  "names:"]
    for i, n in enumerate(names):
        yaml_lines.append(f"  {i}: {n}")
    (dst / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"[分包完成] {dst}  （把整个目录拷给 {owner} 即可）")


def do_list(src, owners_filter):
    names, splits = discover_dataset(src)
    total = sum(len(v) for v in splits.values())
    print(f"\n数据集: {src}   共 {total} 张图")
    for split, pairs in splits.items():
        print(f"  split [{split}]: {len(pairs)} 张")

    counts = {i: set() for i in range(len(names))}
    for pairs in splits.values():
        for img, lbl in pairs:
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    p = line.split()
                    if len(p) >= 5 and p[0].isdigit():
                        counts.setdefault(int(p[0]), set()).add(img.stem)

    id2zh = {}
    for zh in ALIASES:
        cid = match_class_id(zh, names)
        if cid is not None and cid not in id2zh:
            id2zh[cid] = zh
    owner_of = {zh: o for o, zs in OWNERS.items() for zh in zs}

    print(f"\n{'id':>3}  {'数据集类名':<22}{'中文类':<10}{'负责人':<6}{'正样本图数'}")
    unmatched = []
    for i, n in enumerate(names):
        zh = id2zh.get(i, "-")
        owner = owner_of.get(zh, "-")
        if zh == "-":
            unmatched.append(n)
        print(f"{i:>3}  {n:<22}{zh:<10}{owner:<6}{len(counts.get(i, ()))}")
    if unmatched:
        print(f"\n[注意] 以下类名未匹配分工表，请补进脚本 ALIASES: {unmatched}")

    if owners_filter:
        mine = [z for z in OWNERS[owners_filter]]
        miss = [z for z in mine if match_class_id(z, names) is None]
        print(f"\n[{owners_filter}] 名下类别: {mine}")
        if miss:
            print(f"[注意] 其中未匹配: {miss}")


def do_report(runs):
    runs = Path(runs)
    if not runs.exists():
        sys.exit(f"[错误] 找不到训练输出目录 {runs}")
    rows = []
    for run in sorted(runs.iterdir()):
        f = run / "results.csv"
        if not f.exists():
            continue
        with open(f, newline="", encoding="utf-8") as fh:
            recs = list(csv.DictReader(fh))
        if not recs:
            continue
        keys = [k.strip() for k in recs[0].keys()]
        k50 = next((k for k in recs[0] if k.strip() in ("metrics/mAP50(B)", "metrics/mAP_0.5")), None)
        k5095 = next((k for k in recs[0] if k.strip() in ("metrics/mAP50-95(B)", "metrics/mAP_0.5:0.95")), None)
        best = max(recs, key=lambda r: float(r[k5095] or 0) if k5095 else 0)
        rows.append((run.name, float(best[k50]) if k50 else -1,
                     float(best[k5095]) if k5095 else -1, len(recs)))
    print(f"\n{'run':<20}{'mAP50':>10}{'mAP50-95':>12}{'epochs':>9}")
    for n_, a, b, e in sorted(rows, key=lambda r: -r[2]):
        print(f"{n_:<20}{a:>10.4f}{b:>12.4f}{e:>9}")
    if not rows:
        print("（还没有训练结果）")


def do_collect(runs, dest):
    """把每个 run 的 best.pt 归集到 models/<类名>.pt，便于回传统一合并"""
    runs, dest = Path(runs), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for run in sorted(runs.iterdir()):
        best = run / "weights" / "best.pt"
        if best.exists():
            target = dest / f"{run.name}.pt"
            shutil.copy2(best, target)
            print(f"  {run.name} -> {target}  ({best.stat().st_size / 1e6:.1f} MB)")
            n += 1
    print(f"[完成] 共收集 {n} 个权重到 {dest}，把整个目录回传给负责人统一合并")


# ----------------------------- CLI -----------------------------
def add_common(p):
    p.add_argument("--src", default=DEFAULT_SRC, help="数据集目录（本机路径）")
    p.add_argument("--out", default=DEFAULT_OUT, help="单类数据集输出目录")
    p.add_argument("--runs", default=DEFAULT_RUNS, help="训练输出目录")
    return p


def main():
    ap = argparse.ArgumentParser(description="fabric_v7 单类缺陷 YOLO26 训练（本机版）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    add_common(sub.add_parser("list", help="核对类别与样本数"))

    p_t = sub.add_parser("train", help="构建单类数据并训练")
    g = p_t.add_mutually_exclusive_group(required=True)
    g.add_argument("--cls", help="单个类别（中文或拼音缩写）")
    g.add_argument("--owner", choices=list(OWNERS), help="训练某负责人名下全部类")
    g.add_argument("--all", action="store_true", help="训练全部 17 类")
    p_t.add_argument("--device", default="0")
    p_t.add_argument("--epochs", type=int, default=EPOCHS)
    p_t.add_argument("--model", default=MODEL)
    p_t.add_argument("--imgsz", type=int, default=IMGSZ)
    p_t.add_argument("--workers", type=int, default=2 if IS_WIN else 8)
    p_t.add_argument("--copy", action="store_true", help="复制图片而非软链接（Windows 推荐）")
    add_common(p_t)

    p_e = sub.add_parser("export", help="按负责人导出数据分包（在有全量数据的机器上做）")
    ge = p_e.add_mutually_exclusive_group(required=True)
    ge.add_argument("--owner", choices=list(OWNERS))
    ge.add_argument("--all-owners", action="store_true", help="一次性导出 4 个人的分包")
    p_e.add_argument("--out", default=str(SCRIPT_DIR / "fabric_export"), help="分包输出根目录")
    p_e.add_argument("--bg-frac", type=float, default=0.3, help="额外打包的背景图比例")
    p_e.add_argument("--full", action="store_true", help="打包全部图片（不裁剪）")
    p_e.add_argument("--src", default=DEFAULT_SRC)

    p_r = sub.add_parser("resume", help="从 last.pt 续训")
    p_r.add_argument("--run", required=True)
    p_r.add_argument("--device", default="0")

    add_common(sub.add_parser("report", help="汇总本机 mAP"))

    p_c = sub.add_parser("collect", help="归集 best.pt 到 models/")
    p_c.add_argument("--runs", default=DEFAULT_RUNS)
    p_c.add_argument("--dest", default=str(SCRIPT_DIR / "models"))

    args = ap.parse_args()
    print(f"=== fabric_v7 训练脚本 {SCRIPT_VERSION} ===")

    if args.cmd == "list":
        do_list(args.src, None)
    elif args.cmd == "train":
        if args.cls:
            keys = [args.cls]
        elif args.owner:
            keys = OWNERS[args.owner]
        else:
            keys = [z for v in OWNERS.values() for z in v]
        do_train(keys, args.device, args.epochs, args.model, args.imgsz,
                 args.src, args.out, args.runs, args.copy, args.workers)
    elif args.cmd == "export":
        owners = list(OWNERS) if args.all_owners else [args.owner]
        for o in owners:
            do_export(o, args.src, args.out, args.bg_frac, args.full)
    elif args.cmd == "resume":
        do_resume(args.run, args.device)
    elif args.cmd == "report":
        do_report(args.runs)
    elif args.cmd == "collect":
        do_collect(args.runs, args.dest)


if __name__ == "__main__":
    main()
