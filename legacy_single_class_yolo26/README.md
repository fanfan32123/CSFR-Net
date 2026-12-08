# fabric_v7 单类缺陷训练流程（YOLO26 · 17 类 · 各人本机训练版）

> 数据：17 类人造革合成革表面缺陷，2024×2024，共 1807 张（服务器 `/data/anonym1/yf/fabric/fabric_v7`）
> 主模型：**YOLO26**（Ultralytics，`yolo26n/s/m/l/x.pt`）
> 模式：**服务器上按人分包数据 → 各人拷回自己电脑 → 本机各训各的类 → 回传 `best.pt` 统一合并**

---

## 0. 分工表

| 负责人 | 类别 | 数量 |
|---|---|---|
| **Sm** | 胶带、串气、皱印、压印、黑点、白点 | 6 |
| **Yzh** | 脏面条印、接头、垃圾、纸异常 | 4 |
| **Xj** | 横档、重影、污印、破洞 | 4 |
| **Cc** | 纸接、布接、表面损伤 | 3 |

已知样本参考量（截图）：胶带 16、串气 6、皱印 12、压印 10、黑点 2、白点 3 ——
**黑点/白点/串气是极小样本类**，处理见第 5 节。

---

## 1. 第一步（一次性，在有全量数据的机器上做）：核对类别 + 分包

```bash
# 1) 核对 17 个类是否都匹配上分工表
python train.py list --src /data/anonym1/yf/fabric/fabric_v7

# 2) 一次性导出 4 个人的分包
python train.py export --all-owners --src /data/anonym1/yf/fabric/fabric_v7 --out ./fabric_export
```

`list` 会打印每个类的 **数据集真实类名 / 中文类 / 负责人 / 正样本图数**。
若有类显示"未匹配"（多为拼音缩写如 `jiaodai/cq/zy/yy/bmss` 不在别名表里），
把真实名字补进 `train.py` 顶部的 `ALIASES` 再重跑 —— **这一步必须 17 行全绿再分包**。

分包规则：`fabric_export/<负责人>/` 下只含 **本人类别的正样本图 + 30% 其他图作背景**
（`--bg-frac` 可调，`--full` 则打包全量），**标签保持 17 类原样**、附 `data.yaml`，
各人拷回去后本地再按类过滤。只给自己人就够，别外传。

---

## 2. 第二步（每人一次）：本机环境

```bash
pip install -U ultralytics          # 会自动带 torch；建议新建 venv/conda env
python -c "import torch; print(torch.cuda.is_available())"   # 必须 True（N 卡）
```

- 本机没有 NVIDIA 显卡：`--device cpu` 也能跑，但 150 轮很慢，建议先把 `--epochs` 调到 30 试通。
- 显存不够（常见 6~8G）：`--imgsz 640`（或 1024），脚本默认 `imgsz=1280`。
- 目录约定：把 `train.py` 放在自己的 `fabric/` 目录，数据放 `fabric/fabric_v7`（分包内容拷到这儿），
  或任意位置后用 `--src` / 环境变量 `FABRIC_SRC` 指定。

---

## 3. 第三步：各人本机训练

```bash
# Windows
run_all.bat Sm 0                     # Sm 用本机 0 号卡，跑完名下 6 类

# Linux / macOS
bash run_all.sh Yzh 0
```

脚本顺序：`list 核对 → 逐类构建单类数据集 → 训练 → report 汇总 → collect 归集权重`。

只跑单个类 / 自定义参数：

```bash
python train.py train --cls 胶带 --device 0                       # 单个类
python train.py train --cls bmss --device 0 --model yolo26m.pt --imgsz 1536 --epochs 200
python train.py train --owner Xj --device 0 --copy                # Windows 强制复制图片
```

默认参数：`yolo26s.pt`、imgsz 1280、epochs 150、早停 30、batch 自动、种子固定 0。

**单类数据集怎么来的**（自动完成，输出到 `fabric_v7_perclass/<类名>/`）：
- 标签中只保留该类框并重映射为类 0；
- 原数据有 train/val 就沿用；否则 **按正负样本分层切分**（保证 val 里至少有 1 张正样本，
  小样本类会打印"mAP 不可信"警告）；
- 额外混入 15% 无该类框的图当负样本压假阳性；
- Windows 默认复制图片（Linux 用软链接省空间）。

---

## 4. 第四步：回传与汇总

```bash
python train.py report              # 本机各类 mAP50 / mAP50-95
python train.py collect             # 把 best.pt 归集到 models/<类名>.pt
```

每人把 `models/` 目录（内含自己几个类的 `*.pt`）回传给统一负责人，
最终 17 个权重凑齐后再定推理合并脚本：同一张图跑 17 个单类模型，
`model.predict(conf=0.25)` 后按框做 NMS 去重合并输出。

训练过程出问题想续训：

```bash
python train.py resume --run fabric_runs/胶带/weights/last.pt --device 0
```

---

## 5. 极小样本类（黑点 2、白点 3、串气 6 等）

1. val 只有 0~1 张正样本时 **mAP 没有统计意义**，这类请以"人眼看预测图"为准；
2. 主方案仍是单类模型：`--model yolo26m.pt`（更大的预训练特征）+ `--epochs 300`；
3. 强烈建议 **并行做一个 17 类全类模型**（直接用原 data.yaml，
   `yolo detect train data=... model=yolo26m.pt`），小样本类靠类间特征共享常常更好，
   最终每个类取两者验证表现更好的那个；
4. 小样本类优先 **补图**，而不是反复调参。

---

## 6. 纪律与一致性

- 数据集仅供比赛使用，**严禁外传/分享**（数据说明明确要求）；
- 四个人必须保持 **`train.py` 同一版本**（类别映射 `ALIASES`、种子、imgsz 一致才能横向比较），
  改了脚本就在群里同步；
- 只往自己目录写，不要改服务器上的 `fabric_v7` 原目录；
- 各自结果汇总成一张表：类名 / mAP50 / mAP50-95 / 权重文件 / 问题记录。

---

## 附：命令一览

| 命令 | 作用 |
|---|---|
| `train.py list --src <数据目录>` | 核对类别与各类正样本图数 |
| `train.py export --all-owners --src ... --out ...` | 按负责人分包数据（全量机上做一次） |
| `train.py train --owner <Sm\|Yzh\|Xj\|Cc> --device 0` | 跑名下全部类 |
| `train.py train --cls <中文名/缩写> --device 0` | 跑单个类 |
| `train.py train --all --device 0` | 跑全部 17 类（补漏用） |
| `train.py resume --run <last.pt> --device 0` | 续训 |
| `train.py report` | 汇总本机 mAP |
| `train.py collect` | 归集 best.pt 到 `models/` |

常用可选参数：`--src --out --runs --device --model --imgsz --epochs --workers --copy`
