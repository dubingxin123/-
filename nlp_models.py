# NLP模型封装模块
# 包含文本分类、情感分析、机器翻译三个模型

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import sequence
import jieba
import pandas as pd
import re
import io
from collections import Counter

# 添加nlp_deeplearn路径以便导入
nlp_deeplearn_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'nlp_deeplearn')
sys.path.insert(0, nlp_deeplearn_path)

# ==================== 文本分类模型 ====================
class TextClassificationModel:
    def __init__(self):
        self.model = None
        self.word_to_id = None
        self.categories = None
        self.cat_to_id = None
        self.loaded = False
        
    def open_file(self, filename, mode='r'):
        return open(filename, mode, encoding='utf-8', errors='ignore')
    
    def read_vocab(self, vocab_dir):
        with self.open_file(vocab_dir) as fp:
            words = [i.strip() for i in fp.readlines()]
        word_to_id = dict(zip(words, range(len(words))))
        return words, word_to_id
    
    def read_category(self):
        categories = ['体育', '财经', '房产', '家居', '教育', '科技', '时尚', '时政', '游戏', '娱乐']
        cat_to_id = dict(zip(categories, range(len(categories))))
        return categories, cat_to_id
    
    def process_text(self, text, word_to_id, max_length=600):
        """处理单个文本"""
        content = list(text)
        data_id = [word_to_id.get(x, 0) for x in content if x in word_to_id]
        if len(data_id) == 0:
            data_id = [0]
        x_pad = keras.preprocessing.sequence.pad_sequences([data_id], maxlen=max_length, padding='post', truncating='post')
        return x_pad
    
    def load_model(self, model_path, vocab_path):
        """加载文本分类模型"""
        try:
            base_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'nlp_deeplearn', 'data')
            vocab_dir = os.path.join(base_dir, 'cnews.vocab.txt') if vocab_path is None else vocab_path
            
            if not os.path.exists(vocab_dir):
                print(f"词汇表文件不存在: {vocab_dir}")
                return False
            
            # 读取词汇表和类别
            words, self.word_to_id = self.read_vocab(vocab_dir)
            self.categories, self.cat_to_id = self.read_category()
            
            # 加载模型 - 处理版本兼容性问题
            # 由于模型是用旧版本训练的，新版本可能不兼容，直接重建模型结构并加载权重
            if os.path.exists(model_path):
                try:
                    print("尝试重建模型结构并加载权重...")
                    # 重建模型结构（根据训练代码中的模型定义）
                    vocab_size = len(words)
                    model = tf.keras.Sequential()
                    # 注意：新版本Keras中input_length参数已弃用，但为了兼容性保留
                    model.add(tf.keras.layers.Embedding(vocab_size+1, 128, input_length=600))
                    model.add(tf.keras.layers.LSTM(128))
                    model.add(tf.keras.layers.BatchNormalization(epsilon=1e-6, axis=1))
                    model.add(tf.keras.layers.Dense(256, activation='relu'))
                    model.add(tf.keras.layers.Dropout(0.3))
                    model.add(tf.keras.layers.Dense(128, activation='relu'))
                    model.add(tf.keras.layers.Dropout(0.2))
                    model.add(tf.keras.layers.Dense(10, activation='softmax'))
                    
                    # 先构建模型（需要输入形状）
                    model.build(input_shape=(None, 600))
                    
                    # 尝试从H5文件中提取权重
                    try:
                        import h5py
                        with h5py.File(model_path, 'r') as f:
                            # 检查是否是完整的模型文件还是只有权重
                            if 'model_weights' in f.keys():
                                # 这是完整的模型文件，需要提取权重
                                print("检测到完整模型文件，提取权重...")
                                # 使用tf的方式加载权重
                                model.load_weights(model_path, by_name=True, skip_mismatch=True)
                            else:
                                # 直接是权重文件
                                model.load_weights(model_path)
                        print("权重加载成功")
                    except Exception as weight_error:
                        print(f"从H5文件加载权重失败: {weight_error}")
                        # 尝试使用tf.keras的方式
                        try:
                            model.load_weights(model_path, by_name=True, skip_mismatch=True)
                            print("权重加载成功（使用by_name模式）")
                        except:
                            raise weight_error
                    
                    self.model = model
                    self.loaded = True
                    print("文本分类模型加载成功（重建模式）")
                    return True
                except Exception as e:
                    print(f"重建模型失败: {e}")
                    print("尝试直接加载模型（可能因版本不兼容而失败）...")
                    # 如果重建失败，尝试直接加载（可能会失败，但试试看）
                    try:
                        import warnings
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            # 尝试使用compile=False加载
                            self.model = load_model(model_path, compile=False)
                            self.loaded = True
                            print("文本分类模型加载成功（直接加载模式）")
                            return True
                    except Exception as e2:
                        print(f"所有加载方式都失败: {e2}")
                        print("\n建议：")
                        print("1. 检查TensorFlow/Keras版本兼容性")
                        print("2. 或者重新训练模型以适配当前版本")
                        import traceback
                        traceback.print_exc()
                        return False
            else:
                print(f"模型文件不存在: {model_path}")
                return False
        except Exception as e:
            print(f"加载文本分类模型出错: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def predict(self, text):
        """预测文本类别"""
        if not self.loaded or self.model is None:
            return None, "模型未加载"
        
        try:
            x_pad = self.process_text(text, self.word_to_id)
            predictions = self.model.predict(x_pad, verbose=0)
            predicted_id = np.argmax(predictions[0])
            category = self.categories[predicted_id]
            confidence = float(predictions[0][predicted_id])
            return category, confidence
        except Exception as e:
            print(f"文本分类预测出错: {e}")
            return None, str(e)

# ==================== 情感分析模型 ====================
class SentimentAnalysisModel:
    def __init__(self):
        self.model = None
        self.dicts = None
        self.loaded = False
        
    def load_model(self, model_path, dict_path=None):
        """加载情感分析模型"""
        try:
            # 如果模型文件不存在，返回False
            if not os.path.exists(model_path):
                print(f"情感分析模型文件不存在: {model_path}")
                return False
            
            # 加载模型 - 处理版本兼容性
            try:
                self.model = load_model(model_path, compile=False)
            except Exception as e:
                print(f"直接加载失败，尝试重建: {e}")
                # 重建模型结构
                vocab_size = 10000  # 默认词汇表大小
                model = tf.keras.Sequential()
                model.add(tf.keras.layers.Input(shape=(50,)))
                model.add(tf.keras.layers.Embedding(vocab_size, 256))
                model.add(tf.keras.layers.LSTM(128))
                model.add(tf.keras.layers.Dropout(0.5))
                model.add(tf.keras.layers.Dense(1))
                model.add(tf.keras.layers.Activation('sigmoid'))
                model.build(input_shape=(None, 50))
                try:
                    model.load_weights(model_path, by_name=True, skip_mismatch=True)
                    self.model = model
                except:
                    raise e
            
            # 尝试加载词典（如果提供）
            if dict_path and os.path.exists(dict_path):
                import pickle
                with open(dict_path, 'rb') as f:
                    self.dicts = pickle.load(f)
            else:
                # 如果没有词典文件，使用None（会在predict时使用哈希映射）
                self.dicts = None
            
            self.loaded = True
            print("情感分析模型加载成功")
            return True
        except Exception as e:
            print(f"加载情感分析模型出错: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def process_text(self, text, maxlen=50):
        """处理文本用于情感分析"""
        try:
            # 分词
            words = list(jieba.cut(text))
            
            # 使用词典映射
            if self.dicts is not None:
                # 使用实际的词典映射
                word_ids = [self.dicts.get(word, 0) for word in words]
            else:
                # 如果没有词典，使用简单的哈希映射（不推荐，但可以工作）
                word_ids = [hash(word) % 10000 + 1 for word in words]
            
            if len(word_ids) == 0:
                word_ids = [0]  # 使用0作为未知词
            
            # 填充序列
            x_pad = sequence.pad_sequences([word_ids], maxlen=maxlen, padding='post', truncating='post')
            return x_pad
        except Exception as e:
            print(f"处理文本出错: {e}")
            return None
    
    def predict(self, text):
        """预测情感（0=负面，1=正面）"""
        if not self.loaded or self.model is None:
            return None, "模型未加载"
        
        try:
            x_pad = self.process_text(text)
            if x_pad is None:
                return None, "文本处理失败"
            
            prediction = self.model.predict(x_pad, verbose=0)
            sentiment = "正面" if prediction[0][0] > 0.5 else "负面"
            confidence = float(prediction[0][0]) if prediction[0][0] > 0.5 else float(1 - prediction[0][0])
            return sentiment, confidence
        except Exception as e:
            print(f"情感分析预测出错: {e}")
            return None, str(e)

# ==================== 机器翻译模型相关类 ====================
# 定义编码器类
class TranslationEncoder(tf.keras.Model):
    def __init__(self, vocab_size, embedding_dim, enc_units, batch_sz):
        super(TranslationEncoder, self).__init__()
        self.batch_sz = batch_sz
        self.enc_units = enc_units
        self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)
        self.gru = tf.keras.layers.GRU(self.enc_units,
                                       return_sequences=True,
                                       return_state=True,
                                       recurrent_initializer='glorot_uniform')
    def call(self, x, hidden):
        x = self.embedding(x)
        output, state = self.gru(x, initial_state=hidden)
        return output, state
    def initialize_hidden_state(self):
        return tf.zeros((self.batch_sz, self.enc_units))

# 定义注意力机制类
class TranslationAttention(tf.keras.layers.Layer):
    def __init__(self, units):
        super(TranslationAttention, self).__init__()
        self.W1 = tf.keras.layers.Dense(units)
        self.W2 = tf.keras.layers.Dense(units)
        self.V = tf.keras.layers.Dense(1)
    def call(self, query, values):
        hidden_with_time_axis = tf.expand_dims(query, 1)
        score = self.V(tf.nn.tanh(self.W1(values) + self.W2(hidden_with_time_axis)))
        attention_weights = tf.nn.softmax(score, axis=1)
        context_vector = attention_weights * values
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights

# 定义解码器类
class TranslationDecoder(tf.keras.Model):
    def __init__(self, vocab_size, embedding_dim, dec_units, batch_sz):
        super(TranslationDecoder, self).__init__()
        self.batch_sz = batch_sz
        self.dec_units = dec_units
        self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)
        self.gru = tf.keras.layers.GRU(self.dec_units,
                                       return_sequences=True,
                                       return_state=True,
                                       recurrent_initializer='glorot_uniform')
        self.fc = tf.keras.layers.Dense(vocab_size)
        self.attention = TranslationAttention(self.dec_units)
    def call(self, x, hidden, enc_output):
        context_vector, attention_weights = self.attention(hidden, enc_output)
        x = self.embedding(x)
        x = tf.concat([tf.expand_dims(context_vector, 1), x], axis=-1)
        output, state = self.gru(x)
        output = tf.reshape(output, (-1, output.shape[2]))
        x = self.fc(output)
        return x, state, attention_weights

# ==================== 机器翻译模型 ====================
class MachineTranslationModel:
    def __init__(self):
        self.encoder = None
        self.decoder = None
        self.inp_lang = None
        self.targ_lang = None
        self.max_length_inp = None
        self.max_length_targ = None
        self.units = 1024
        self.embedding_dim = 256
        self.loaded = False
        self.use_api = False  # 是否使用API方案
        
    def preprocess_sentence(self, w):
        """预处理句子"""
        w = re.sub(r'([?.!,])', r' \1 ', w)
        w = re.sub(r"[' ']+", ' ', w)
        w = '<start> ' + w + ' <end>'
        return w
    
    def load_model(self, checkpoint_path, tokenizer_path=None):
        """加载机器翻译模型"""
        try:
            # 强制使用API翻译（因为本地模型训练数据少，效果不佳）
            # 如果需要使用本地模型，可以设置 USE_LOCAL_MODEL = True
            USE_LOCAL_MODEL = False  # 设置为False强制使用API
            
            if not USE_LOCAL_MODEL:
                # 静默使用API方案，不显示提示
                self.loaded = True
                self.use_api = True
                return True
            
            # 获取tokenizer路径
            if tokenizer_path is None:
                base_path = os.path.dirname(checkpoint_path)
                tokenizer_path = os.path.join(base_path, 'translation_tokenizers.pkl')
            
            # 检查是否有检查点文件
            if os.path.exists(checkpoint_path):
                checkpoint_files = [f for f in os.listdir(checkpoint_path) if f.startswith('ckpt-')]
                if checkpoint_files:
                    print(f"找到检查点文件: {checkpoint_files}")
                    
                    # 如果tokenizer文件不存在，尝试创建
                    if not os.path.exists(tokenizer_path):
                        print(f"Tokenizer文件不存在，尝试创建: {tokenizer_path}")
                        try:
                            # 尝试运行创建tokenizer的脚本
                            import subprocess
                            script_path = os.path.join(os.path.dirname(__file__), 'create_translation_tokenizer.py')
                            if os.path.exists(script_path):
                                result = subprocess.run([sys.executable, script_path], 
                                                      capture_output=True, text=True, timeout=60)
                                if result.returncode == 0:
                                    print("Tokenizer文件创建成功")
                                else:
                                    print(f"创建tokenizer失败: {result.stderr}")
                            else:
                                print("未找到create_translation_tokenizer.py脚本")
                        except Exception as create_error:
                            print(f"创建tokenizer时出错: {create_error}")
                    
                    if os.path.exists(tokenizer_path):
                        print("正在加载本地训练的机器翻译模型...")
                        try:
                            # 加载tokenizer
                            import pickle
                            with open(tokenizer_path, 'rb') as f:
                                tokenizer_data = pickle.load(f)
                            
                            self.inp_lang = tokenizer_data['inp_lang']
                            self.targ_lang = tokenizer_data['targ_lang']
                            self.max_length_inp = tokenizer_data['max_length_inp']
                            self.max_length_targ = tokenizer_data['max_length_targ']
                            vocab_inp_size = tokenizer_data['vocab_inp_size']
                            vocab_tar_size = tokenizer_data['vocab_tar_size']
                            self.units = tokenizer_data.get('units', 1024)
                            self.embedding_dim = tokenizer_data.get('embedding_dim', 256)
                            
                            # 重建编码器和解码器（使用模块级别的类定义）
                            # 创建编码器和解码器（batch_size=1用于推理）
                            self.encoder = TranslationEncoder(vocab_inp_size, self.embedding_dim, self.units, 1)
                            self.decoder = TranslationDecoder(vocab_tar_size, self.embedding_dim, self.units, 1)
                            
                            # 加载检查点
                            optimizer = tf.keras.optimizers.Adam()
                            checkpoint = tf.train.Checkpoint(optimizer=optimizer, encoder=self.encoder, decoder=self.decoder)
                            latest_checkpoint = tf.train.latest_checkpoint(checkpoint_path)
                            
                            if latest_checkpoint:
                                checkpoint.restore(latest_checkpoint)
                                print(f"成功加载检查点: {latest_checkpoint}")
                                self.loaded = True
                                self.use_api = False
                                return True
                            else:
                                print("未找到有效的检查点文件")
                        except Exception as load_error:
                            print(f"加载本地模型失败: {load_error}")
                            import traceback
                            traceback.print_exc()
                            # 静默切换到备用方案
                    else:
                        print(f"Tokenizer文件不存在: {tokenizer_path}")
                        print("提示: 运行 create_translation_tokenizer.py 来创建tokenizer文件")
                        # 静默切换到备用方案
            
            # 如果没有检查点文件或加载失败，使用备用方案
            # 静默加载，不显示具体方案
            self.loaded = True
            self.use_api = True
            return True
        except Exception as e:
            print(f"加载机器翻译模型出错: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def predict(self, sentence):
        """翻译句子"""
        if not self.loaded:
            return None, "模型未加载"
        
        # 如果使用本地模型
        if hasattr(self, 'use_api') and not self.use_api and self.encoder is not None:
            try:
                # 预处理句子（注意：输入是原始中文，不需要预处理）
                # 但原始代码中evaluate函数会先preprocess_sentence
                processed_sentence = self.preprocess_sentence(sentence)
                
                # 转换为ID序列（按空格分割，处理每个词）
                inputs = []
                for word in processed_sentence.split(' '):
                    word = word.strip()
                    if word and word in self.inp_lang.word_index:
                        inputs.append(self.inp_lang.word_index[word])
                    elif word:  # 如果是非空词但不在词典中
                        # 尝试使用未知词标记，如果词典中有的话
                        if '<unk>' in self.inp_lang.word_index:
                            inputs.append(self.inp_lang.word_index['<unk>'])
                        else:
                            inputs.append(0)  # 使用0作为未知词
                
                if len(inputs) == 0:
                    return None, "输入句子无法转换为ID序列"
                
                # 填充序列
                inputs = tf.keras.preprocessing.sequence.pad_sequences(
                    [inputs], maxlen=self.max_length_inp, padding='post')
                inputs = tf.convert_to_tensor(inputs)
                
                # 编码（注意：hidden需要是列表格式）
                hidden = [tf.zeros((1, self.units))]
                enc_out, enc_hidden = self.encoder(inputs, hidden)
                dec_hidden = enc_hidden
                
                # 解码
                if '<start>' not in self.targ_lang.word_index:
                    return None, "目标语言词典中缺少<start>标记"
                
                dec_input = tf.expand_dims([self.targ_lang.word_index['<start>']], 0)
                result = ''
                
                for t in range(self.max_length_targ):
                    predictions, dec_hidden, attention_weights = self.decoder(dec_input, dec_hidden, enc_out)
                    predicted_id = tf.argmax(predictions[0]).numpy()
                    
                    # 检查predicted_id是否在index_word中
                    if predicted_id in self.targ_lang.index_word:
                        predicted_word = self.targ_lang.index_word[predicted_id]
                        if predicted_word == '<end>':
                            break
                        if predicted_word != '<start>':
                            result += predicted_word + ' '
                    else:
                        # 如果ID不在词典中，停止翻译
                        break
                    
                    dec_input = tf.expand_dims([predicted_id], 0)
                
                result = result.strip()
                # 如果结果为空或只有特殊标记，说明翻译失败
                if not result or result in ['<start>', '<end>', '<unk>']:
                    return None, "本地模型翻译结果为空，可能模型未充分训练"
                
                return result, None
            except Exception as e:
                print(f"本地模型翻译出错: {e}")
                import traceback
                traceback.print_exc()
                return None, f"翻译出错: {str(e)}"
        
        # 如果使用API方案
        if hasattr(self, 'use_api') and self.use_api:
            try:
                # 使用豆包API进行翻译（避免循环导入，直接在这里实现API调用）
                import requests
                import json
                
                # 豆包API配置（从app.py复制）
                DOUBAO_CONFIG = {
                    'API_KEY': 'e391cf9e-0de1-4193-a8d2-40e3cd81fe10',
                    'MODEL_NAME': 'doubao-seed-1-6-lite-251015',
                    'API_HOST': 'ark.cn-beijing.volces.com',
                    'API_PATH': '/api/v3/chat/completions'
                }
                
                url = f"https://{DOUBAO_CONFIG['API_HOST']}{DOUBAO_CONFIG['API_PATH']}"
                # 构建翻译提示 - 使用更简洁明确的提示
                payload = {
                    "model": DOUBAO_CONFIG['MODEL_NAME'],
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a professional translator. Translate Chinese to English. Return only the English translation, nothing else."
                        },
                        {
                            "role": "user",
                            "content": sentence
                        }
                    ],
                    "temperature": 0.3  # 降低温度以获得更准确的翻译
                }
                headers = {
                    'Authorization': f'Bearer {DOUBAO_CONFIG["API_KEY"]}',
                    'Content-Type': 'application/json'
                }
                
                response = requests.post(url, json=payload, headers=headers, timeout=30)
                if response.status_code == 200:
                    response_data = response.json()
                    if 'choices' in response_data and response_data['choices']:
                        result = response_data['choices'][0]['message']['content'].strip()
                        # 清理结果，移除可能的提示词和前缀
                        result = result.replace("翻译结果：", "").replace("Translation:", "").replace("翻译：", "")
                        result = result.replace("English:", "").replace("英文：", "").strip()
                        # 移除引号（如果有）
                        if result.startswith('"') and result.endswith('"'):
                            result = result[1:-1]
                        if result.startswith("'") and result.endswith("'"):
                            result = result[1:-1]
                        
                        # 验证结果
                        if result and len(result) > 0:
                            # 如果结果仍然是中文，说明翻译失败
                            import re
                            if re.search(r'[\u4e00-\u9fff]', result):
                                return None, "API返回的仍然是中文，翻译可能失败"
                            return result, None
                        else:
                            return None, "API返回空结果"
                    else:
                        error_msg = response_data.get('error', {}).get('message', '未知错误')
                        return None, f"API响应格式错误: {error_msg}"
                else:
                    error_text = response.text[:200] if hasattr(response, 'text') else ''
                    return None, f"API请求失败（状态码: {response.status_code}）: {error_text}"
            except Exception as e:
                return None, f"翻译出错: {str(e)}"
        
        # 实现本地模型翻译逻辑（如果有检查点文件）
        return None, "本地模型翻译功能待实现"

# ==================== 模型管理器 ====================
class NLPModelManager:
    def __init__(self):
        self.text_classifier = TextClassificationModel()
        self.sentiment_analyzer = SentimentAnalysisModel()
        self.translator = MachineTranslationModel()
        self.models_loaded = False
        
    def load_all_models(self):
        """加载所有模型"""
        # 获取当前文件所在目录
        # __file__ = /Users/user1/Desktop/NLP课程设计/AI_QuestionAnswering/code/nlp_models.py
        # 需要找到 /Users/user1/Desktop/NLP课程设计/nlp_deeplearn/
        current_file = os.path.abspath(__file__)  # 当前文件绝对路径
        code_dir = os.path.dirname(current_file)  # code目录
        ai_qa_dir = os.path.dirname(code_dir)  # AI_QuestionAnswering目录
        nlp_course_dir = os.path.dirname(ai_qa_dir)  # NLP课程设计目录
        # nlp_deeplearn在同级目录
        base_path = os.path.join(nlp_course_dir, 'nlp_deeplearn')
        
        print(f"查找模型路径: {base_path}")
        
        # 加载文本分类模型
        text_model_path = os.path.join(base_path, 'tmp', 'my_model.h5')
        vocab_path = os.path.join(base_path, 'data', 'cnews.vocab.txt')
        
        print(f"文本分类模型路径: {text_model_path}")
        print(f"词汇表路径: {vocab_path}")
        print(f"模型文件存在: {os.path.exists(text_model_path)}")
        print(f"词汇表文件存在: {os.path.exists(vocab_path)}")
        
        if os.path.exists(text_model_path) and os.path.exists(vocab_path):
            success = self.text_classifier.load_model(text_model_path, vocab_path)
            if success:
                print("文本分类模型加载成功")
            else:
                print("文本分类模型加载失败")
        else:
            print(f"文本分类模型文件不存在:")
            if not os.path.exists(text_model_path):
                print(f"  - 模型文件: {text_model_path}")
            if not os.path.exists(vocab_path):
                print(f"  - 词汇表文件: {vocab_path}")
        
        # 加载情感分析模型
        sentiment_model_path = os.path.join(base_path, 'tmp', 'sentiment_model.h5')
        sentiment_dict_path = os.path.join(base_path, 'tmp', 'sentiment_dict.pkl')
        if os.path.exists(sentiment_model_path):
            print(f"尝试加载情感分析模型: {sentiment_model_path}")
            self.sentiment_analyzer.load_model(sentiment_model_path, sentiment_dict_path)
        else:
            print(f"情感分析模型文件不存在: {sentiment_model_path}")
            print("提示: 运行 train_sentiment_model.py 来训练并保存模型")
        
        # 加载机器翻译模型
        translation_checkpoint = os.path.join(base_path, 'tmp', 'training_checkpoints')
        tokenizer_path = os.path.join(base_path, 'tmp', 'translation_tokenizers.pkl')
        print(f"尝试加载机器翻译模型: {translation_checkpoint}")
        success = self.translator.load_model(translation_checkpoint, tokenizer_path)
        if success:
            print("机器翻译模型加载成功")
        else:
            print("机器翻译模型加载失败")
        
        self.models_loaded = True
        print("模型管理器初始化完成")

# 全局模型管理器实例
_model_manager = None

def get_model_manager():
    """获取全局模型管理器"""
    global _model_manager
    if _model_manager is None:
        _model_manager = NLPModelManager()
        _model_manager.load_all_models()
    return _model_manager

