# 训练并保存情感分析模型
# 基于 nlp_deeplearn/code/10_3_2.py

import os
import sys
import pandas as pd
from tensorflow.keras.preprocessing import sequence
import jieba
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation
from tensorflow.keras.layers import Embedding
from tensorflow.keras.layers import LSTM
from tensorflow.keras import Input
import time
from sklearn import metrics
import pickle

# 添加nlp_deeplearn路径
# 获取当前文件所在目录
current_file = os.path.abspath(__file__)  # 当前文件绝对路径
code_dir = os.path.dirname(current_file)  # code目录
ai_qa_dir = os.path.dirname(code_dir)  # AI_QuestionAnswering目录
nlp_course_dir = os.path.dirname(ai_qa_dir)  # NLP课程设计目录
# nlp_deeplearn在同级目录
base_path = os.path.join(nlp_course_dir, 'nlp_deeplearn')
data_path = os.path.join(base_path, 'data')
tmp_path = os.path.join(base_path, 'tmp')

sys.path.insert(0, base_path)

print("开始训练情感分析模型...")
print(f"数据路径: {data_path}")
print(f"模型保存路径: {tmp_path}")

# 读取正负情感语料
# 尝试使用不同的引擎读取Excel文件
try:
    # 先尝试使用openpyxl（适用于.xlsx文件）
    neg = pd.read_excel(os.path.join(data_path, 'neg.xls'), header=None, index_col=None, engine='openpyxl')
    pos = pd.read_excel(os.path.join(data_path, 'pos.xls'), header=None, index_col=None, engine='openpyxl')
except:
    try:
        # 如果失败，尝试使用xlrd（适用于.xls文件）
        neg = pd.read_excel(os.path.join(data_path, 'neg.xls'), header=None, index_col=None, engine='xlrd')
        pos = pd.read_excel(os.path.join(data_path, 'pos.xls'), header=None, index_col=None, engine='xlrd')
    except Exception as e:
        print(f"读取Excel文件失败: {e}")
        print("请安装必要的依赖:")
        print("  pip install xlrd openpyxl")
        raise

# 给训练语料贴标签
pos['mark'] = 1
neg['mark'] = 0

# 分词
cut_word = lambda x: list(jieba.cut(x))
pn_all = pd.concat([pos, neg], ignore_index=True)
pn_all[0] = pn_all[0].astype(str)
pn_all['words'] = pn_all[0].apply(cut_word)

# 读取评论数据（如果存在）
try:
    try:
        comment = pd.read_excel(os.path.join(data_path, 'sum.xls'), engine='openpyxl')
    except:
        comment = pd.read_excel(os.path.join(data_path, 'sum.xls'), engine='xlrd')
    comment = comment[comment['rateContent'].notnull()]
    comment['words'] = comment['rateContent'].apply(cut_word)
    pn_comment = pd.concat([pn_all['words'], comment['words']], ignore_index=True)
except Exception as e:
    print(f"读取评论数据失败，仅使用正负情感语料: {e}")
    pn_comment = pn_all['words']

# 建立词典
w = []
for i in pn_comment:
    w.extend(i)
dicts = pd.DataFrame(pd.Series(w).value_counts())
del w, pn_comment
dicts['id'] = list(range(1, len(dicts)+1))

# 创建词到ID的映射字典
word_to_id = dict(zip(dicts.index, dicts['id']))
# 添加未知词
word_to_id['<UNK>'] = 0

get_sent = lambda x: [word_to_id.get(word, 0) for word in x]
pn_all['sent'] = pn_all['words'].apply(get_sent)

# 填充序列
maxlen = 50
pn_all['sent'] = list(sequence.pad_sequences(pn_all['sent'], maxlen=maxlen, padding='post', truncating='post'))

# 准备训练数据
x_all = np.array(list(pn_all['sent']))
y_all = np.array(list(pn_all['mark']))
x_train, x_test, y_train, y_test = train_test_split(x_all, y_all, test_size=0.25, random_state=42)

print(f'训练集形状: {x_train.shape}')
print(f'测试集形状: {x_test.shape}')

# 搭建LSTM模型
vocab_size = len(dicts) + 1
model = Sequential()
model.add(Input(shape=(50,)))
model.add(Embedding(vocab_size, 256))
model.add(LSTM(128))
model.add(Dropout(0.5))
model.add(Dense(1))
model.add(Activation('sigmoid'))
model.summary()

# 编译模型
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# 训练模型
print("开始训练...")
timeA = time.time()
history = model.fit(x_train, y_train, batch_size=16, epochs=10, validation_data=(x_test, y_test), verbose=1)
timeB = time.time()
print(f'训练时间: {int(timeB-timeA)} 秒')

# 评估模型
y_pred = model.predict(x_test).round().astype(int)
acc = metrics.accuracy_score(y_test, y_pred)
print(f'测试集准确率: {acc:.4f}')
print('分类报告:')
print(metrics.classification_report(y_test, y_pred))

# 保存模型
model_path = os.path.join(tmp_path, 'sentiment_model.h5')
dict_path = os.path.join(tmp_path, 'sentiment_dict.pkl')

print(f"保存模型到: {model_path}")
model.save(model_path)
print("模型保存成功")

# 保存词典
print(f"保存词典到: {dict_path}")
with open(dict_path, 'wb') as f:
    pickle.dump(word_to_id, f)
print("词典保存成功")

print("情感分析模型训练完成！")

