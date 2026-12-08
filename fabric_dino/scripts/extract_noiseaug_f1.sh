#!/bin/bash
# 提取 clean / noise_15 / noise_30 三档测试集 F1 对比（只推理+评测，不训练）
# 用法：bash scripts/extract_noiseaug_f1.sh        （GPU 换卡：GPU=2 bash ...）
cd /data/anonym1/yf/fabric/fabric_dino || exit 1
PYT=/data/anonym1/anaconda3/envs/yolo26_env/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
IMG=data/fabric_coco_official/test
GPU=${GPU:-3}
VS="baseline baseline_s1 noiseaug_s0 noiseaug_s1"
CONDS="clean noise_15 noise_30"
RAW=work_dirs/noiseaug_f1_raw.txt
: > "$RAW"

# 1) 补齐缺失的退化推理 pkl（已有的自动跳过）
for V in $VS; do
  W=/data/anonym1/yf/fabric/runs_clean/$V/weights/best.pt
  [ -f "$W" ] || { echo "[skip] $V 无权重"; continue; }
  need=""
  for C in $CONDS; do [ -f "work_dirs/rob_$V/rob_$C.pkl" ] || need="$need $C"; done
  [ -z "$need" ] && continue
  need=$(echo $need | tr ' ' ',' | sed 's/^,//')
  echo "[$V] 推理 $need ..."
  ROB_CONDS=$need CUDA_VISIBLE_DEVICES=$GPU $PYT -u scripts/robustness_eval.py \
    "$W" "$G" "$IMG" "work_dirs/rob_$V" 1024 > /dev/null 2>&1
done

# 2) 逐档打印最佳F1行，同时落到 RAW 供差值表解析
for C in $CONDS; do
  echo
  echo "==================== 测试条件：$C ===================="
  for V in $VS; do
    P="work_dirs/rob_$V/rob_$C.pkl"
    [ -f "$P" ] || { echo "$(printf %-13s $V) 缺 pkl"; continue; }
    L=$($PYT -u scripts/sweep_competition_metrics.py "$P" "$G" 2>&1 | grep "最佳F1:" | head -1 | sed 's/.*最佳F1: //')
    printf '%s\t%s\t%s\n' "$C" "$V" "$L" >> "$RAW"
    printf '%-13s %s\n' "$V" "$L"
  done
done

# 3) 差值表：noiseaug 双种子均值 − baseline 双种子均值
echo
echo "==================== F1 / R 差值表 ===================="
$PYT - "$RAW" <<'PY'
import re, sys
def num(pat, s):
    m = re.search(pat, s)
    return float(m.group(1)) if m else None

rows = {}
for line in open(sys.argv[1]):
    parts = line.rstrip('\n').split('\t')
    if len(parts) < 3 or not parts[2].strip():
        continue
    rec = (num(r'(?<![A-Za-z])R\s*=\s*([0-9.]+)', parts[2]),
           num(r'F1\s*=\s*([0-9.]+)', parts[2]),
           num(r'过检\s*=\s*([0-9.]+)', parts[2]))
    if rec[0] is not None or rec[1] is not None:
        rows[(parts[0], parts[1])] = rec

BASE = ['baseline', 'baseline_s1']
AUG = ['noiseaug_s0', 'noiseaug_s1']
CONDS = ['clean', 'noise_15', 'noise_30']

def get(cond, vs, idx):
    vals = []
    for grp in vs:
        r = rows.get((cond, grp))
        if r and r[idx] is not None:
            vals.append(r[idx])
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

print('%-10s | %-22s | %-22s | %s' % ('条件', 'baseline(F1/R)', 'noiseaug(F1/R)', 'ΔF1 / ΔR'))
print('-' * 88)
for cond in CONDS:
    bf, bc = get(cond, BASE, 1); br, _ = get(cond, BASE, 0)
    af, ac = get(cond, AUG, 1);  ar, _ = get(cond, AUG, 0)
    def fmt(v, n):
        return ('%.3f(%d种子)' % (v, n)) if v is not None else '  --  '
    if None in (bf, af, br, ar):
        print('%-10s | %-22s | %-22s | 数据不全' % (cond, fmt(bf, bc), fmt(af, ac)))
        continue
    print('%-10s | %-22s | %-22s | %+.3f / %+.3f' %
          (cond, fmt(bf, bc), fmt(af, ac), af - bf, ar - br))

print('-' * 88)
_, c0 = get('clean', AUG, 1); _, c3 = get('noise_30', AUG, 1)
if c0 == 2 and c3 == 2:
    bf, _ = get('clean', BASE, 1);  af, _ = get('clean', AUG, 1)
    bfn, _ = get('noise_30', BASE, 1); afn, _ = get('noise_30', AUG, 1)
    d0, d3 = af - bf, afn - bfn
    ok_cost = d0 >= -0.02
    ok_gain = d3 >= 0.02
    print('判据：clean ΔF1=%+.3f（代价，需 ≥ -0.02）→ %s' % (d0, '通过' if ok_cost else '不通过'))
    print('      noise_30 ΔF1=%+.3f（收益，需 ≥ +0.02）→ %s' % (d3, '通过' if ok_gain else '不通过'))
    print('结论：%s' % ('噪声增强有效，可进主线' if (ok_cost and ok_gain) else
                        '不满足"clean 不掉 + noise_30 回升"，保持 baseline 为主线'))
else:
    print('结论：数据不全（noiseaug 双种子未全部评测完），暂不判定')
PY
echo
echo "==================== 图像级 / 实例级检出率（IoU≥0.5, conf=0.05） ===================="
PYD=/data/anonym1/anaconda3/envs/dino-5090/bin/python
for COND in clean noise_30; do
  echo "--- $COND ---"
  for V in $VS; do
    P="work_dirs/rob_$V/rob_$COND.pkl"
    [ -f "$P" ] || continue
    printf '%-13s ' "$V"
    $PYD -u scripts/metric_variants.py "$G" "$P" 0.05 2>&1 | sed -n '5p'
  done
done
echo NOISEAUG_F1_DONE
