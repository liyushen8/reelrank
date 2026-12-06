# ReelRank

面向电影目录的搜索与个性化推荐服务。搜索解决标题拼错、输入不完整和同名版本区分的问题。推荐根据历史喜欢的电影返回尚未评分的候选。两个入口共用电影目录，结果附带命中的召回通道。

## 运行

Python 3.10 及以上即可运行，使用标准库。从 [GroupLens](https://grouplens.org/datasets/movielens/latest/) 下载 MovieLens Latest Small，解压到本地 `data/ml-latest-small/`。也可以将 `--data` 直接指向下载的 ZIP。

```bash
python -m reelrank --data data/ml-latest-small -k 5 search "interstelalr"
python -m reelrank --data data/ml-latest-small -k 10 recommend 1
python -m reelrank --data data/ml-latest-small evaluate --output metrics.json
python -m unittest discover -s tests -v
```

启动只读 HTTP 服务后，索引在启动时构建一次。可以从浏览器或终端访问：

```bash
python -m reelrank --data data/ml-latest-small serve --port 8000
```

| 路由 | 示例 |
| --- | --- |
| 搜索 | `/search?q=interstelalr&k=5&method=rerank` |
| 推荐 | `/recommend?user=1&k=10&method=hybrid` |
| 健康检查 | `/health` |

## 搜索

1. 标题归一化，处理大小写、重音、尾置冠词和年份。
2. 两路召回分别使用词项倒排上的 BM25 和字符三元组倒排上的 Dice 相似度。默认每路最多保留 60 个候选。
3. 用 RRF 融合候选，再按标题精确匹配、字符相似度和指定年份重排。返回结果来源，便于定位候选是被哪一路召回的。

从目录按固定种子构造 300 条查询，三类各 100 条。同名条目在不指定年份时共享标签。这是合成标题查询基准，没有线上搜索日志。

| 方法 | 精确标题 NDCG@10 | 截断标题 NDCG@10 | 拼写错误 NDCG@10 | 拼写错误 Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.996 | 0.960 | 0.719 | 0.830 |
| BM25 + 字符召回融合 | 0.996 | 0.952 | 0.895 | 1.000 |
| 融合 + 重排 | 1.000 | 0.951 | 0.945 | 1.000 |

字符召回改善了错拼，也扩大了候选池。截断查询的排名略降，因此保留了一键切换的 BM25 基线。

## 推荐

ItemCF 用高评分的共同交互建立带收缩的电影近邻表，再用用户近期喜欢的影片生成候选。类型通道从历史提取带时间衰减的偏好，热门通道提供通用候选和冷启动回退。三路各最多召回 100 项，用加权 RRF 排序，已评分条目从展示候选剔除。

将 100,836 条评分按**全局时间**划分为训练、验证、测试三段，事件数为 70,585、15,125、15,126。融合权重在验证期选择，随后用训练和验证期的交互重建索引，再评估测试期。测试期中的四星及以上评分作为正例。评估目录只含切点前出现过的电影，并单列被排除的 963 条冷物品正例。

| 方法 | 有历史用户 NDCG@10（29 人） | 全量 NDCG@10（95 人） | 全量 Recall@10 |
| --- | ---: | ---: | ---: |
| 热门 | 0.1350 | 0.3037 | 0.0763 |
| ItemCF + 热门回退 | 0.1414 | 0.3057 | 0.0750 |
| 三路融合 | 0.1548 | 0.3098 | 0.0776 |

66 名无历史用户使用热门回退，三种方法在该分组的 NDCG@10 均为 0.3779。这个切分下的暖用户样本较小，结果只用于对比实现和分析误差。没有做曝光偏差校正或线上 A/B 实验。

完整切片和数据指纹见 [benchmark JSON](benchmarks/movielens-small.json)。本次实验使用 [MovieLens Latest Small 的公开镜像快照](https://github.com/smanihwr/ml-latest-small/tree/ba3cd91761e54faa64483456b619d1a1f4d70971)，包含 9,742 部电影。原始数据不随仓库分发，数据使用条件见 [GroupLens 说明](https://grouplens.org/datasets/movielens/latest/)。
