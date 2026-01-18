import os
import json
import requests
from jieba import lcut, add_word
import tensorflow as tf
from Seq2Seq import Encoder, Decoder
from flask import Flask, render_template, request, jsonify
from nlp_models import get_model_manager

# 代码11-18 调用Flask前端
# 设置参数
data_path = '../data/ids'  # 数据路径
embedding_dim = 256  # 词嵌入维度
hidden_dim = 512  # 隐层神经元个数
checkpoint_path = '../tmp/model'  # 模型参数保存的路径
MAX_LENGTH = 50  # 句子的最大词长
CONST = {'_BOS': 0, '_EOS': 1, '_PAD': 2, '_UNK': 3}

# 豆包API配置
DOUBAO_CONFIG = {
    'API_KEY': 'e391cf9e-0de1-4193-a8d2-40e3cd81fe10',  # 用户提供的API Token
    'MODEL_NAME': 'doubao-seed-1-6-lite-251015',  # 用户指定的1.6lite模型（修正后的格式）
    'API_HOST': 'ark.cn-beijing.volces.com',
    'API_PATH': '/api/v3/chat/completions'
}

# 聊天预测
def chat(sentence='你好'):
    # 初始化所有词语的哈希表
    table = tf.lookup.StaticHashTable(  # 初始化后即不可变的通用哈希表。
                initializer=tf.lookup.TextFileInitializer(
                    os.path.join(data_path, 'all_dict.txt'),
                    tf.string,
                    tf.lookup.TextFileIndex.WHOLE_LINE,
                    tf.int64,
                    tf.lookup.TextFileIndex.LINE_NUMBER
                ),  # 要使用的表初始化程序。有关支持的键和值类型，请参见HashTable内核。
                default_value=CONST['_UNK'] - len(CONST)  # 表中缺少键时使用的值。
            )

    # 实例化编码器和解码器
    encoder = Encoder(table.size().numpy() + len(CONST), embedding_dim, hidden_dim)
    decoder = Decoder(table.size().numpy() + len(CONST), embedding_dim, hidden_dim)
    optimizer = tf.keras.optimizers.Adam()  # 优化器
    # 模型保存路径
    checkpoint = tf.train.Checkpoint(optimizer=optimizer, encoder=encoder, decoder=decoder)
    # 导入训练参数
    checkpoint.restore(tf.train.latest_checkpoint(checkpoint_path))
    # 给句子添加开始和结束标记
    sentence = '_BOS' + sentence + '_EOS'
    # 读取字段
    with open(os.path.join(data_path, 'all_dict.txt'), 'r', encoding='utf-8') as f:
        all_dict = f.read().split()
    # 构建: 词-->id的映射字典
    word2id = {j: i+len(CONST) for i, j in enumerate(all_dict)}
    word2id.update(CONST)
    # 构建: id-->词的映射字典
    id2word = dict(zip(word2id.values(), word2id.keys()))
    # 分词时保留_EOS 和 _BOS
    for i in ['_EOS', '_BOS']:
        add_word(i)
    # 添加识别不到的词，用_UNK表示
    inputs = [word2id.get(i, CONST['_UNK']) for i in lcut(sentence)]
    # 长度填充
    inputs = tf.keras.preprocessing.sequence.pad_sequences(
        [inputs], maxlen=MAX_LENGTH, padding='post', value=CONST['_PAD'])
    # 将数据转为tensorflow的数据类型
    inputs = tf.convert_to_tensor(inputs)
    # 空字符串，用于保留预测结果
    result = ''

    # 编码
    enc_out, enc_hidden = encoder(inputs)
    dec_hidden = enc_hidden
    dec_input = tf.expand_dims([word2id['_BOS']], 0)

    for t in range(MAX_LENGTH):
        # 解码
        predictions, dec_hidden, attention_weights = decoder(dec_input, dec_hidden, enc_out)
        # 预测出词语对应的id
        predicted_id = tf.argmax(predictions[0]).numpy()
        # 通过字典的映射，用id寻找词，遇到_EOS停止输出
        if id2word.get(predicted_id, '_UNK') == '_EOS': 
            break
        # 未预测出来的词用_UNK替代
        result += id2word.get(predicted_id, '_UNK')
        dec_input = tf.expand_dims([predicted_id], 0)
    return result # 返回预测结果

# 豆包API调用函数
def call_doubao_api(sentence):
    try:
        url = f"https://{DOUBAO_CONFIG['API_HOST']}{DOUBAO_CONFIG['API_PATH']}"
        payload = {
            "model": DOUBAO_CONFIG['MODEL_NAME'],
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant."
                },
                {
                    "role": "user",
                    "content": sentence
                }
            ]
        }
        headers = {
            'Authorization': f'Bearer {DOUBAO_CONFIG["API_KEY"]}',
            'Content-Type': 'application/json'
        }
        
        print(f"API请求URL: {url}")
        print(f"API请求参数: {json.dumps(payload, ensure_ascii=False)}")
        print(f"API请求头: {headers}")
        
        # 使用requests库发送请求
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        
        print(f"API响应状态码: {response.status_code}")
        print(f"API响应内容: {response.text}")
        
        # 检查HTTP状态码
        if response.status_code != 200:
            print(f"API请求失败，状态码: {response.status_code}, 响应: {response.text}")
            return f"抱歉，API请求失败（状态码: {response.status_code}）。"
        
        # 解析返回结果
        response_data = response.json()
        if 'choices' in response_data and response_data['choices']:
            content = response_data['choices'][0]['message']['content']
            print(f"成功获取回复: {content}")
            return content
        else:
            print(f"API响应中没有choices字段或choices为空: {response_data}")
            return "抱歉，我暂时无法回答这个问题。"
    except requests.exceptions.RequestException as e:
        print(f"豆包API网络请求出错: {e}")
        import traceback
        traceback.print_exc()
        return f"抱歉，网络请求出错: {str(e)}"
    except json.JSONDecodeError as e:
        print(f"豆包API响应解析出错: {e}")
        try:
            print(f"原始响应: {response.text}")
        except:
            print("无法获取原始响应")
        return "抱歉，响应解析出错。"
    except Exception as e:
        print(f"豆包API调用出错: {e}")
        import traceback
        traceback.print_exc()
        return f"抱歉，发生错误: {str(e)}"

# 实例化APP
app = Flask(__name__, static_url_path='/static')

# 初始化模型管理器（延迟加载）
model_manager = None

def get_or_init_model_manager():
    """获取或初始化模型管理器"""
    global model_manager
    if model_manager is None:
        try:
            model_manager = get_model_manager()
            print("模型初始化完成")
        except Exception as e:
            print(f"模型初始化失败: {e}")
            import traceback
            traceback.print_exc()
    return model_manager

# 豆包聊天路由
@app.route('/message', methods=['POST'])
def reply():
    """定义应答函数，用于获取输入信息并返回相应的答案"""
    # 从请求中获取参数信息
    req_msg = request.form.get('msg', '')
    if not req_msg:
        return jsonify({'text': '请输入您的问题'})
    
    # 调用豆包API生成回答信息
    res_msg = call_doubao_api(req_msg)
    # 如果接受到的内容为空，则给出相应的回复
    if not res_msg or res_msg.strip() == '': 
        res_msg = '我们来聊聊天吧'
    return jsonify({'text': res_msg})

# 文本分类路由
@app.route('/classify', methods=['POST'])
def classify_text():
    """文本分类接口"""
    try:
        req_msg = request.form.get('text', '') or request.json.get('text', '')
        if not req_msg:
            return jsonify({'error': '请输入要分类的文本'}), 400
        
        model_manager = get_or_init_model_manager()
        if model_manager is None or not model_manager.text_classifier.loaded:
            return jsonify({'error': '文本分类模型未加载'}), 500
        
        category, confidence = model_manager.text_classifier.predict(req_msg)
        if category is None:
            return jsonify({'error': f'分类失败: {confidence}'}), 500
        
        return jsonify({
            'text': req_msg,
            'category': category,
            'confidence': round(confidence, 4)
        })
    except Exception as e:
        print(f"文本分类出错: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# 情感分析路由
@app.route('/sentiment', methods=['POST'])
def analyze_sentiment():
    """情感分析接口"""
    try:
        req_msg = request.form.get('text', '') or request.json.get('text', '')
        if not req_msg:
            return jsonify({'error': '请输入要分析的文本'}), 400
        
        model_manager = get_or_init_model_manager()
        if model_manager is None or not model_manager.sentiment_analyzer.loaded:
            return jsonify({
                'error': '情感分析模型未加载',
                'message': '情感分析模型需要先训练并保存。请先运行训练脚本生成模型文件。'
            }), 500
        
        sentiment, confidence = model_manager.sentiment_analyzer.predict(req_msg)
        if sentiment is None:
            return jsonify({'error': f'情感分析失败: {confidence}'}), 500
        
        return jsonify({
            'text': req_msg,
            'sentiment': sentiment,
            'confidence': round(confidence, 4)
        })
    except Exception as e:
        print(f"情感分析出错: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# 机器翻译路由
@app.route('/translate', methods=['POST'])
def translate_text():
    """机器翻译接口"""
    try:
        req_msg = request.form.get('text', '') or request.json.get('text', '')
        if not req_msg:
            return jsonify({'error': '请输入要翻译的文本'}), 400
        
        model_manager = get_or_init_model_manager()
        if model_manager is None or not model_manager.translator.loaded:
            return jsonify({
                'error': '机器翻译模型未加载',
                'message': '机器翻译模型需要完整的检查点文件。请确保模型已训练并保存检查点。'
            }), 500
        
        translated, error = model_manager.translator.predict(req_msg)
        if translated is None:
            return jsonify({'error': f'翻译失败: {error}'}), 500
        
        return jsonify({
            'text': req_msg,
            'translated': translated
        })
    except Exception as e:
        print(f"机器翻译出错: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# 综合分析路由（同时进行文本分类和情感分析）
@app.route('/analyze', methods=['POST'])
def analyze_text():
    """综合分析接口（文本分类+情感分析）"""
    try:
        req_msg = request.form.get('text', '') or request.json.get('text', '')
        if not req_msg:
            return jsonify({'error': '请输入要分析的文本'}), 400
        
        result = {'text': req_msg}
        errors = []
        
        model_manager = get_or_init_model_manager()
        
        if model_manager is None:
            return jsonify({'error': '模型管理器未初始化'}), 500
        
        # 文本分类
        if model_manager.text_classifier.loaded:
            try:
                category, confidence = model_manager.text_classifier.predict(req_msg)
                if category:
                    result['classification'] = {
                        'category': category,
                        'confidence': round(confidence, 4)
                    }
                else:
                    errors.append(f'文本分类失败: {confidence}')
            except Exception as e:
                errors.append(f'文本分类出错: {str(e)}')
        else:
            errors.append('文本分类模型未加载')
        
        # 情感分析
        if model_manager.sentiment_analyzer.loaded:
            try:
                sentiment, confidence = model_manager.sentiment_analyzer.predict(req_msg)
                if sentiment:
                    result['sentiment'] = {
                        'sentiment': sentiment,
                        'confidence': round(confidence, 4)
                    }
                else:
                    errors.append(f'情感分析失败: {confidence}')
            except Exception as e:
                errors.append(f'情感分析出错: {str(e)}')
        else:
            errors.append('情感分析模型未加载')
        
        # 如果有错误，添加到结果中
        if errors:
            result['warnings'] = errors
        
        # 如果没有任何结果，返回错误
        if 'classification' not in result and 'sentiment' not in result:
            return jsonify({
                'error': '无法进行分析',
                'details': errors,
                'message': '请确保至少有一个模型已加载'
            }), 500
        
        return jsonify(result)
    except Exception as e:
        print(f"综合分析出错: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route("/")
def index(): 
    """在网页上展示对话"""
    return render_template('index.html')

# 启动APP
if __name__ == '__main__': 
    # 初始化模型（可选，也可以延迟加载）
    try:
        model_manager = get_or_init_model_manager()
        if model_manager:
            print("模型初始化完成")
    except Exception as e:
        print(f"模型初始化失败: {e}")
        import traceback
        traceback.print_exc()
        print("应用将继续运行，但部分功能可能不可用")
    
    app.run(host='127.0.0.1', port=8808, debug=True)