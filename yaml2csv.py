import yaml
import os
import csv
import random

with open("config.yaml", "r", encoding="utf-8") as config_file:
    cfg = yaml.safe_load(config_file)

data_dir = cfg["data_dir"]
csv_dir = cfg.get("csv_dir", "./data/chinese/csv")
train_file = cfg["train_file"]
cv_file = cfg["cv_file"]
test_file = cfg["test_file"]

os.makedirs(csv_dir, exist_ok=True)

all_pairs = []

# 遍历所有yml文件
for filename in os.listdir(data_dir):
    if filename.endswith(".yml") or filename.endswith(".yaml"):
        path = os.path.join(data_dir, filename)
        with open(path, "r", encoding="utf-8") as data_file:
            data = yaml.safe_load(data_file)
            conversations = data.get("conversations", [])
            for pair in conversations:
                if isinstance(pair, list) and len(pair) >= 2:
                    question = str(pair[0]).strip()
                    answer = str(pair[1]).strip()
                    if question and answer:
                        all_pairs.append((question, answer))

print(f"共收集 {len(all_pairs)} 条问答对。")

# 打乱顺序
random.shuffle(all_pairs)

# 划分数据集
total = len(all_pairs)
train_end = int(total * 0.7)
cv_end = train_end + int(total * 0.1)

train_pairs = all_pairs[:train_end]
cv_pairs = all_pairs[train_end:cv_end]
test_pairs = all_pairs[cv_end:]

def write_csv(pairs, filename):
    with open(filename, "w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["Question", "Answer"])
        writer.writerows(pairs)

write_csv(train_pairs, os.path.join(csv_dir, train_file))
write_csv(cv_pairs, os.path.join(csv_dir, cv_file))
write_csv(test_pairs, os.path.join(csv_dir, test_file))

print(f"训练集: {len(train_pairs)}，交叉验证集: {len(cv_pairs)}，测试集: {len(test_pairs)}")
print(f"已保存到 {csv_dir}")