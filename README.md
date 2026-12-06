# ReelRank

用 MovieLens 做的电影搜索和推荐。搜索用了 BM25 和字符三元组，对拼错的片名也能召回。推荐侧融合 ItemCF、类型偏好和热门候选。

## 跑一下

下载 [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/)，解压到 `data/ml-latest-small/`。Python 3.10+，无需装依赖。

```bash
python -m reelrank --data data/ml-latest-small search "interstelalr"
python -m reelrank --data data/ml-latest-small recommend 1
python -m reelrank --data data/ml-latest-small evaluate
```

## 离线结果

拼写错误查询的 NDCG@10 从 **0.719** 到 **0.945**。推荐按时间切分，在 29 名有历史的测试用户上，NDCG@10 从 **0.135** 到 **0.155**。截断查询的表现略降。查询由电影标题构造，结果来自本地离线实验。

[完整评测](benchmarks/movielens-small.json)
