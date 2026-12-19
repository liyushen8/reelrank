# 广告排序实验 · 从点击预估到多任务学习

问题一：加入历史兴趣后，点击预测能改善多少？问题二：点击与转化共享哪些特征？第三个独立实验验证图文向量如何进入排序模型。

## 复现

在仓库根目录执行以下命令。建议 Python 3.12 独立环境，CPU 即可。首次下载需要访问 Hugging Face。

```bash
cd ad_rank
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell 使用 .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python download.py
python train.py events.tsv
python rank.py
```

可选的图文实验需要额外下载 CIFAR-10 测试文件和 TinyCLIP 权重。也可以在文件名后传入本地模型目录。

```bash
python -m pip install -r requirements-clip.txt
python download.py --images
python creative.py images.parquet
```

测试环境为 PyTorch 2.16.0 CPU、NumPy 2.3.5、pandas 2.2.3、scikit-learn 1.8.0、Transformers 4.48.3、Pillow 13.0.0、PyArrow 26.0.1。训练会更新同名 JSON。记录中的 counts 按训练、验证、测试排列，每项依次为曝光、点击、点击且转化数量。指标数组依次为 AUC（越高越好）、LogLoss（越低越好）。

## 真实广告日志

使用 [Criteo Attribution](https://huggingface.co/datasets/criteo/criteo-attribution-dataset) 按时间排列的前 200,000 条曝光。下载脚本只保留表头和这些完整记录。数据遵循 CC BY-NC-SA 4.0，仅作非商业学习。引用 Diemert 等，[Attribution Modeling Increases Efficiency of Bidding in Display Advertising](https://arxiv.org/abs/1707.06409)，2017。仓库不分发原始日志。

- 用户 ID 除以 10 的余数 0–7 用于训练，8 用于验证，9 用于测试。三组分别有 160,118、19,994、19,888 条曝光。衡量同一时段对不同用户的泛化，不评估未来流量。
- 只用训练集建立 campaign 和 cat1–9 的词表。每条记录最多取同用户更早点击的 8 个 campaign。假设历史点击即时可见，同一时间戳不互看。未知类别有独立编码，0 用于补齐。转化时间、归因、费用、后续点击次数均不进模型。
- 点击标签取 click，联合标签取 click × conversion。conversion 指曝光后 30 天内观察到转化，可能被多个曝光共享。CVR 只在测试集的 6,903 次点击中评估，其中 984 次带转化。这里不能识别某条广告造成的增量转化。
- 固定种子 17，Adam 学习率 0.003，批量 1,024，训练 5 轮。按验证 BCE 最小值选择轮次，多任务取两项 BCE 的均值。本次真实日志均选第 1 轮。只跑一次，未验证差异显著性。

[原始结果](criteo.json) · 各列为 AUC / LogLoss

| 模型 | 全量点击 | 有历史的点击 | 点击且转化 | 点击后转化 |
|---|---|---|---|---|
| DeepFM | .6758 / .5994 | .6538 / .6344 | — | — |
| 历史平均池化 | .6761 / .5993 | .6599 / .6306 | — | — |
| DIN | .6764 / .5990 | .6690 / .6262 | — | — |
| DIN + ESMM | .6735 / .6005 | .6660 / .6257 | .8220 / .1590 | .8297 / .3098 |
| DIN + PLE + ESMM | .6744 / .5997 | .6714 / .6222 | .8240 / .1586 | .8313 / .3087 |

1,464 条测试曝光有历史点击，占 7.36%。在这个子集上，DIN 对比平均池化的点击 AUC 高 0.0092，全量只高 0.0003。加入 PLE 后联合 AUC 高约 0.0020，单任务 DIN 仍有最高的全量点击 AUC。采样日志的概率不能直接用于生产出价。

## 读代码的顺序

1. [train.py](train.py) 的 prepare 先构造特征、历史和两个标签。每行代表一次曝光。
2. [models.py](models.py) 的 Ranker 把类别编码成 8 维向量。DeepFM 将单字段、两两交互和 MLP 的打分相加。平均池化与 DIN 使用相同的预测头结构，后者给每条历史行为计算与当前广告相关的权重。
3. ESMM 同时输出 p 和 p × q，p 代表点击概率，q 代表点击后的条件转化概率。未点击曝光也参与联合损失。PLE 版本使用两层专家，每层两个专属专家和一个共享专家，门控按样本混合特征。这里实现论文核心机制，网络规模和训练配置有简化。
4. [rank.py](rank.py) 演示同一广告位按 1000 × 联合概率 × 转化出价排序。假设广告 A 点击概率 12%、联合概率 0.6%、出价 20 元，广告 B 分别为 6%、1.2%、15 元。B 以 180 元超过 A 的 120 元。该例使用手设输入，未做真实竞价回放。

## 独立图文实验

Criteo 不含可关联的素材。取 [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10) 测试文件前 500 张图片，按类别生成英文描述，奇数下标故意错配到下一类别。[TinyCLIP](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M) 冻结参数，拼接图像、文本向量与余弦相似度，经线性层投影到 16 维。匹配和错配平均余弦分别为 0.394 和 0.330。

[creative.py](creative.py) 固定种子 43 模拟 50,000 条曝光。点击和转化概率由用户兴趣是否符合图片类别、图文是否匹配共同决定。因此模拟器刻意让素材有预测价值。两组均输入素材 ID 和兴趣分组，只有后一组加入图文特征。

| [模拟测试结果](creative.json) | 点击 AUC | 联合 AUC | CVR AUC |
|---|---:|---:|---:|
| PLE + ESMM（含 DIN） | .6090 | .6413 | .5490 |
| 同上 + TinyCLIP | .6159 | .6526 | .5542 |

该实验验证图文编码和排序的连接。真实收益还需要含素材 ID、图文与曝光反馈的配套数据及线上实验。

参考论文：[DeepFM](https://arxiv.org/abs/1703.04247) · [DIN](https://arxiv.org/abs/1706.06978) · [ESMM](https://arxiv.org/abs/1804.07931) · [PLE](https://doi.org/10.1145/3383313.3412236)
