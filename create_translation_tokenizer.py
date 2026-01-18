# 创建机器翻译模型的tokenizer文件
# 用于从已有的检查点文件加载本地模型

import os
import sys
import re
import io
import tensorflow as tf
import pickle

# 获取路径
current_file = os.path.abspath(__file__)
code_dir = os.path.dirname(current_file)
ai_qa_dir = os.path.dirname(code_dir)
nlp_course_dir = os.path.dirname(ai_qa_dir)
base_path = os.path.join(nlp_course_dir, 'nlp_deeplearn')
data_path = os.path.join(base_path, 'data')
tmp_path = os.path.join(base_path, 'tmp')

print("创建机器翻译tokenizer文件...")
print(f"数据路径: {data_path}")
print(f"保存路径: {tmp_path}")

# 准备数据集
def preprocess_sentence(w):
    w = re.sub(r'([?.!,])', r' \1 ', w)
    w = re.sub(r"[' ']+", ' ', w)
    w = '<start> ' + w + ' <end>'
    return w

def create_dataset(path, num_examples):
    lines = io.open(path, encoding='UTF-8').read().strip().split('\n')
    word_pairs = [[preprocess_sentence(w) for w in l.split('\t')] for l in lines[:num_examples]]
    # 返回格式：(英文, 中文)，对应(目标语言, 输入语言)
    en, ch = zip(*word_pairs)
    return list(en), list(ch)  # 转换为列表

def tokenize(lang):
    lang_tokenizer = tf.keras.preprocessing.text.Tokenizer(filters='')
    lang_tokenizer.fit_on_texts(lang)
    tensor = lang_tokenizer.texts_to_sequences(lang)
    tensor = tf.keras.preprocessing.sequence.pad_sequences(tensor, padding='post')
    return tensor, lang_tokenizer

def load_dataset(path, num_examples=None):
    # 原始代码中：targ_lang是英文（目标语言），inp_lang是中文（输入语言）
    # create_dataset返回：(英文列表, 中文列表)
    # 注意：原始代码中 create_dataset 返回 zip(*word_pairs)，展开后是 (英文, 中文)
    # 但在 load_dataset 中：targ_lang, inp_lang = create_dataset(...)
    # 所以 targ_lang 对应英文，inp_lang 对应中文
    en_list, ch_list = create_dataset(path, num_examples)
    # 中文是输入语言，英文是目标语言（与原始代码保持一致）
    input_tensor, inp_lang_tokenizer = tokenize(ch_list)  # 中文tokenizer
    target_tensor, targ_lang_tokenizer = tokenize(en_list)  # 英文tokenizer
    return input_tensor, target_tensor, inp_lang_tokenizer, targ_lang_tokenizer

def max_length(tensor):
    return max(len(t) for t in tensor)

# 加载数据（使用与训练时相同的参数）
path_to_file = os.path.join(data_path, 'en-ch.txt')
num_examples = 2000  # 与训练时保持一致

print(f"读取数据文件: {path_to_file}")
if not os.path.exists(path_to_file):
    print(f"错误: 数据文件不存在: {path_to_file}")
    sys.exit(1)

try:
    input_tensor, target_tensor, inp_lang, targ_lang = load_dataset(path_to_file, num_examples)
except Exception as e:
    print(f"加载数据出错: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

max_length_targ, max_length_inp = max_length(target_tensor), max_length(input_tensor)

vocab_inp_size = len(inp_lang.word_index) + 1
vocab_tar_size = len(targ_lang.word_index) + 1

print(f"输入最大长度: {max_length_inp}")
print(f"输出最大长度: {max_length_targ}")
print(f"输入词汇表大小: {vocab_inp_size}")
print(f"输出词汇表大小: {vocab_tar_size}")

# 保存tokenizer
tokenizer_path = os.path.join(tmp_path, 'translation_tokenizers.pkl')
print(f"\n保存tokenizer到: {tokenizer_path}")

tokenizer_data = {
    'inp_lang': inp_lang,
    'targ_lang': targ_lang,
    'max_length_inp': max_length_inp,
    'max_length_targ': max_length_targ,
    'vocab_inp_size': vocab_inp_size,
    'vocab_tar_size': vocab_tar_size,
    'units': 1024,
    'embedding_dim': 256
}

try:
    with open(tokenizer_path, 'wb') as f:
        pickle.dump(tokenizer_data, f)
    print("✓ Tokenizer文件创建成功！")
    print(f"\n现在可以加载本地模型了。")
    print(f"检查点文件位置: {os.path.join(tmp_path, 'training_checkpoints')}")
    print(f"Tokenizer文件位置: {tokenizer_path}")
except Exception as e:
    print(f"保存tokenizer文件失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
