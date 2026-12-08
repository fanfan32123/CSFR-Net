"""RepeatFactorSampler (RFS) for mmdet 3.x — 复刻旧配置 repeat_thr 语义。

按类别频率计算 repeat factor：rf_c = max(1, sqrt(repeat_thr / f_c))，
f_c 为包含类别 c 的图像占比。图像级 repeat = 其所有标注类别的最大 rf。
稀有类（如 yy ~0.7%）被重复采样，常见类不受影响。与旧 8GB 版配置行为一致。

兼容 mmengine build_dataloader 注入的 shuffle/seed 参数。
"""
import math

import numpy as np
from mmengine.dist import get_dist_info, sync_random_seed
from torch.utils.data import Sampler

from mmdet.registry import DATA_SAMPLERS


@DATA_SAMPLERS.register_module()
class RepeatFactorSampler(Sampler):

    def __init__(self,
                 dataset,
                 repeat_thr: float = 0.01,
                 shuffle: bool = True,
                 seed=None,
                 **kwargs) -> None:
        rank, world_size = get_dist_info()
        self.rank = rank
        self.world_size = world_size
        self.dataset = dataset
        self.shuffle = shuffle
        if seed is None:
            seed = sync_random_seed()
        self.seed = seed
        self.epoch = 0

        n_images = len(dataset)
        num_classes = len(dataset.metainfo['classes'])

        # 每类图像占比 + 图像级类别集合（直接从 data_list 读，版本无关）
        img_labels = []
        cat_img_count = np.zeros(num_classes)
        for info in dataset.data_list:
            labels = {int(inst['bbox_label']) for inst in info['instances']}
            img_labels.append(labels)
            for lb in labels:
                cat_img_count[lb] += 1
        f = cat_img_count / max(n_images, 1)
        rf_class = np.maximum(1.0, np.sqrt(repeat_thr / np.maximum(f, 1e-12)))

        # 图像级 repeat factor（取图上所有类别的最大值；无标注图为 1）
        rf_img = np.ones(n_images)
        for img_idx, labels in enumerate(img_labels):
            if labels:
                rf_img[img_idx] = max(rf_class[lb] for lb in labels)

        # 展开为索引序列（整数次 + 小数次按概率，构造期固定种子保证可复现）
        rng = np.random.RandomState(42)
        indices = []
        for i, r in enumerate(rf_img):
            n = int(r)
            if rng.rand() < (r - n):
                n += 1
            indices.extend([i] * max(n, 1))
        self.indices = np.array(indices, dtype=np.int64)

        # 分布式切分（与 DefaultSampler 相同的 padding 策略）
        self.num_samples = int(math.ceil(len(self.indices) / world_size))
        self.total_size = self.num_samples * world_size

        print(f'[RepeatFactorSampler] repeat_thr={repeat_thr}, '
              f'source={n_images}, expanded={len(self.indices)}, '
              f'max_rf={rf_img.max():.2f}')

    def __iter__(self):
        if self.shuffle:
            g = np.random.RandomState(self.seed + self.epoch)
            indices = self.indices[g.permutation(len(self.indices))].tolist()
        else:
            indices = self.indices.tolist()
        # pad 到 total_size
        if len(indices) < self.total_size:
            indices += indices[:(self.total_size - len(indices))]
        indices = indices[self.rank:self.total_size:self.world_size]
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch
