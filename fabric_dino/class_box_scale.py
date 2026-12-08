"""类别级框缩放增强

用途：官方数据集的 train / test 标注粒度不一致（wy 1.54x、zmty 1.58x），
      模型在 train 上学到的框尺寸比 test 需要的偏小 → 在训练时对这两个类的
      GT 框做随机放大抖动，使模型对更大的框也有响应。

用法（config 内）：
    custom_imports = dict(imports=['class_box_scale'], allow_failed_imports=False)
    train_pipeline 中插入：
        dict(type='ClassBoxScale', class_scales={3: (1.0, 1.8), 5: (1.0, 1.8)}, prob=0.7)
"""
import numpy as np
from mmdet.registry import TRANSFORMS
from mmcv.transforms import BaseTransform
from mmdet.structures.bbox import BaseBoxes


@TRANSFORMS.register_module()
class ClassBoxScale(BaseTransform):
    """对指定类别的 GT 框做等比缩放（中心不变、按图像边界裁剪）"""

    def __init__(self, class_scales, prob=1.0):
        self.class_scales = {int(k): tuple(v) for k, v in class_scales.items()}
        self.prob = prob

    def transform(self, results):
        if np.random.rand() > self.prob:
            return results
        bboxes = results.get('gt_bboxes')
        labels = results.get('gt_bboxes_labels')
        if bboxes is None or labels is None or len(bboxes) == 0:
            return results

        H, W = results['img_shape'][:2]
        # mmdet 3.x 的 gt_bboxes 可能是 BaseBoxes（如 HorizontalBoxes）
        is_boxes_obj = isinstance(bboxes, BaseBoxes)
        if is_boxes_obj:
            arr = bboxes.tensor.detach().cpu().numpy().astype(np.float32).copy()
        else:
            arr = np.array(bboxes, dtype=np.float32, copy=True)
        changed = False
        for i, lb in enumerate(labels):
            rng = self.class_scales.get(int(lb))
            if rng is None:
                continue
            s = np.random.uniform(rng[0], rng[1])
            if abs(s - 1.0) < 1e-3:
                continue
            x1, y1, x2, y2 = arr[i]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            w, h = (x2 - x1) * s, (y2 - y1) * s
            nx1, ny1 = cx - w / 2.0, cy - h / 2.0
            nx2, ny2 = cx + w / 2.0, cy + h / 2.0
            # 裁剪到图像内
            nx1 = max(0.0, min(nx1, W - 1.0))
            ny1 = max(0.0, min(ny1, H - 1.0))
            nx2 = max(nx1 + 1.0, min(nx2, W))
            ny2 = max(ny1 + 1.0, min(ny2, H))
            arr[i] = [nx1, ny1, nx2, ny2]
            changed = True

        if changed:
            results['gt_bboxes'] = bboxes.__class__(arr) if is_boxes_obj else arr
        return results

    def __repr__(self):
        return "%s(class_scales=%s, prob=%s)" % (
            self.__class__.__name__, self.class_scales, self.prob)
