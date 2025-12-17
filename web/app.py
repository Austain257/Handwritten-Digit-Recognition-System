import os
import sys
import base64
import numpy as np
from PIL import Image
from io import BytesIO
from flask import Flask, render_template, request, jsonify

# 添加项目根目录到 Python 路径，以便导入 mnist_recognition
# 使用 insert(0) 确保优先搜索项目根目录
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from mnist_recognition import MNISTRecognizer

app = Flask(__name__)

# 初始化识别器
recognizer = MNISTRecognizer()
model_path = os.path.join(os.path.dirname(__file__), '..', 'mnist_model.pkl')

try:
    if os.path.exists(model_path):
        recognizer.load_model(model_path)
        print(f"模型加载成功: {model_path}")
    else:
        print(f"警告: 模型文件不存在于 {model_path}")
except Exception as e:
    print(f"加载模型出错: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': '没有上传文件'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '未选择文件'}), 400
    
    try:
        # 保存临时文件
        temp_path = os.path.join(os.path.dirname(__file__), 'temp_upload.png')
        file.save(temp_path)
        
        # 预测
        # 默认尝试多位数识别，因为它可以处理单个数也可以处理多个数
        result = recognizer.predict_multi_digit(temp_path)
        
        # 清理临时文件
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        return jsonify({'result': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_canvas', methods=['POST'])
def predict_canvas():
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': '没有图像数据'}), 400
    
    image_data = data['image']
    
    try:
        # 处理 base64 图像数据
        # 格式通常是 "data:image/png;base64,......"
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        
        # 保存为临时文件
        temp_path = os.path.join(os.path.dirname(__file__), 'temp_canvas.png')
        with open(temp_path, 'wb') as f:
            f.write(image_bytes)
            
        # 预测
        result = recognizer.predict_multi_digit(temp_path)
        
        # 清理临时文件
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        return jsonify({'result': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
