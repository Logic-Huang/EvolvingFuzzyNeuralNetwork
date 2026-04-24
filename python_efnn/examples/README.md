# EFNN CSV 示例

## 数据格式
- 每一行一个样本
- 前 `n-1` 列是特征
- 最后一列是标签（建议二分类使用 `-1` / `1`）

可直接用 `sample_binary_dataset.csv` 试跑。

## 运行示例
```bash
python python_efnn/examples/train_with_csv.py \
  --csv python_efnn/examples/sample_binary_dataset.csv \
  --offline-ratio 0.3 \
  --stream-ratio 0.4

# 推荐：先打乱再切分（更稳定）
python python_efnn/examples/train_with_csv.py \
  --csv python_efnn/examples/sample_binary_dataset.csv \
  --offline-ratio 0.5 \
  --stream-ratio 0.25 \
  --shuffle \
  --seed 42
```

> 说明：运行该脚本需要安装 `numpy` 和 `pandas`。
