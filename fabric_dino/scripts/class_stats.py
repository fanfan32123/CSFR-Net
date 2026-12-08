# 统计每个类在 train 里的图片分布，为单类专家准备数据
import json, collections

gt = json.load(open('data/fabric_coco_official/annotations/instances_train.json'))
names = {c['id']: c['name'] for c in gt['categories']}
img_cls = collections.defaultdict(set)
for a in gt['annotations']:
    img_cls[a['image_id']].add(a['category_id'])
cnt = collections.Counter()
for iid, cs in img_cls.items():
    for c in cs:
        cnt[c] += 1
tot = len(gt['images'])
box = collections.Counter(a['category_id'] for a in gt['annotations'])

# 每类的目标尺寸
sizes = collections.defaultdict(list)
for a in gt['annotations']:
    sizes[a['category_id']].append((a['bbox'][2] * a['bbox'][3]) ** 0.5)
import statistics
print("%-9s %8s %8s %10s %10s" % ("类", "含该类图数", "该类框数", "空图(负样本)", "中位边长px"))
for c in sorted(names):
    print("%-9s %8d %8d %10d %10.1f"
          % (names[c], cnt[c], box[c], tot - cnt[c], statistics.median(sizes[c])))
print("\n训练集总图数:", tot, " 总框数:", len(gt['annotations']))
