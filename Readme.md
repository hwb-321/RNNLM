### 语料库
https://github.com/gunthercox/chatterbot-corpus
https://www.modelscope.cn/datasets/DAMO_NLP/BQ_Corpus

### 模型结构
字级建模（不分词，直接用汉字作为基本单元）
Encoder/Decoder 权重共享
动态 padding & mask
梯度裁剪

### Task
#### 构建词表
加入特殊符号：<PAD>, <BOS>, <EOS>, <UNK>
#### 数据编码
#### 权重共享