"""
MNIST手写数字识别 - 使用28x28像素的标准数据集
比sklearn的8x8 digits数据集精度更高，更适合识别用户手写图片
"""

import numpy as np
from PIL import Image, ImageFilter
import pickle
import os
from scipy import ndimage
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report


class MNISTRecognizer:
    """使用MNIST数据集的数字识别器"""
    
    def __init__(self, use_pca=True, n_components=100):
        self.use_pca = use_pca
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components) if use_pca else None
        self.classifier = None
        self.is_trained = False
        
    def load_data(self, sample_size=10000):
        """
        加载MNIST数据集
        
        Args:
            sample_size: 使用的样本数（完整数据集有70000张，训练较慢）
        """
        print("正在加载MNIST数据集（首次下载约需几分钟）...")
        mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
        
        X, y = mnist.data, mnist.target.astype(int)
        
        # 采样以加快训练速度
        if sample_size and sample_size < len(X):
            indices = np.random.choice(len(X), sample_size, replace=False)
            X, y = X[indices], y[indices]
        
        self.X = X
        self.y = y
        print(f"数据集大小: {X.shape[0]} 样本, 每个样本 {X.shape[1]} 特征 (28x28像素)")
        return X, y
    
    def train(self, test_size=0.2, classifier_type='svm'):
        """训练模型"""
        if self.X is None:
            self.load_data()
        
        # 划分数据集
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=42, stratify=self.y
        )
        
        print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")
        
        # 标准化
        print("标准化数据...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # PCA降维
        if self.use_pca:
            print(f"PCA降维到 {self.n_components} 维...")
            X_train_processed = self.pca.fit_transform(X_train_scaled)
            X_test_processed = self.pca.transform(X_test_scaled)
            print(f"保留方差: {np.sum(self.pca.explained_variance_ratio_)*100:.1f}%")
        else:
            X_train_processed = X_train_scaled
            X_test_processed = X_test_scaled
        
        # 训练分类器
        print(f"\n训练 {classifier_type.upper()} 分类器...")
        if classifier_type == 'svm':
            self.classifier = SVC(kernel='rbf', gamma='scale', C=5, random_state=42)
        elif classifier_type == 'knn':
            self.classifier = KNeighborsClassifier(n_neighbors=5, weights='distance', n_jobs=-1)
        elif classifier_type == 'ensemble':
            # 集成多个分类器，投票决定最终结果
            knn1 = KNeighborsClassifier(n_neighbors=3, weights='distance', metric='manhattan', n_jobs=-1)
            knn2 = KNeighborsClassifier(n_neighbors=5, weights='distance', metric='euclidean', n_jobs=-1)
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            self.classifier = VotingClassifier(
                estimators=[('knn_manhattan', knn1), ('knn_euclidean', knn2), ('rf', rf)],
                voting='hard'
            )
        else:
            self.classifier = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        
        self.classifier.fit(X_train_processed, y_train)
        
        # 评估
        train_acc = accuracy_score(y_train, self.classifier.predict(X_train_processed))
        test_acc = accuracy_score(y_test, self.classifier.predict(X_test_processed))
        
        print(f"训练准确率: {train_acc*100:.2f}%")
        print(f"测试准确率: {test_acc*100:.2f}%")
        
        self.is_trained = True
        return test_acc
    
    def preprocess_image(self, image_path, debug=False):
        """预处理用户图片为28x28格式，优化对9的识别"""
        img = Image.open(image_path).convert('L')
        img_array = np.array(img, dtype=np.float64)
        
        # 反转颜色（使数字变亮，背景变暗）
        img_array = 255 - img_array
        
        # 更宽松的自适应阈值，保留更多细节
        non_zero = img_array[img_array > 5]
        if len(non_zero) > 0:
            threshold = max(10, np.percentile(non_zero, 15))  # 降低阈值
        else:
            threshold = 10
        
        # 应用阈值并二值化
        img_array[img_array < threshold] = 0
        img_array[img_array >= threshold] = 255
        img_array = img_array.astype(np.uint8)
        
        # 使用形态学膨胀加粗笔画
        # 根据图片大小动态调整膨胀程度
        img_size = max(img_array.shape)
        dilate_size = max(4, img_size // 40)  # 增加膨胀量
        struct = ndimage.generate_binary_structure(2, 2)  # 使用8连通
        img_array = ndimage.binary_dilation(img_array > 0, struct, iterations=dilate_size).astype(np.uint8) * 255
        
        # 找边界并裁剪
        rows = np.any(img_array > 0, axis=1)
        cols = np.any(img_array > 0, axis=0)
        
        if rows.any() and cols.any():
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]
            digit = img_array[rmin:rmax+1, cmin:cmax+1]
            
            # 缩放到20x20，保持比例（MNIST标准）
            h, w = digit.shape
            if h > w:
                new_h = 20
                new_w = max(1, int(w * 20 / h))
            else:
                new_w = 20
                new_h = max(1, int(h * 20 / w))
            
            digit_img = Image.fromarray(digit)
            digit_img = digit_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            digit_resized = np.array(digit_img)
            
            # 居中放入28x28画布（留4像素边距）
            canvas = np.zeros((28, 28), dtype=np.uint8)
            y_offset = (28 - new_h) // 2
            x_offset = (28 - new_w) // 2
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = digit_resized
            
            img_array = canvas
        else:
            img = Image.fromarray(img_array)
            img = img.resize((28, 28), Image.Resampling.LANCZOS)
            img_array = np.array(img)
        
        if debug:
            print("预处理后的28x28图像（#=高亮, .=低亮）:")
            for i in range(0, 28, 2):
                row = img_array[i]
                print(''.join(['#' if v > 100 else '.' if v > 30 else ' ' for v in row[::2]]))
        
        return img_array.flatten().astype(np.float64)
    
    def predict(self, image_path):
        """预测图片中的单个数字"""
        if not self.is_trained:
            raise ValueError("请先训练模型或加载已训练的模型")
        
        # 预处理
        X = self.preprocess_image(image_path).reshape(1, -1)
        
        # 标准化和降维
        X_scaled = self.scaler.transform(X)
        if self.use_pca:
            X_processed = self.pca.transform(X_scaled)
        else:
            X_processed = X_scaled
        
        prediction = self.classifier.predict(X_processed)
        return int(prediction[0])
    
    def predict_single_digit(self, img_array):
        """预测单个已预处理的数字图像"""
        if not self.is_trained:
            raise ValueError("请先训练模型或加载已训练的模型")
        
        X = img_array.flatten().reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        if self.use_pca:
            X_processed = self.pca.transform(X_scaled)
        else:
            X_processed = X_scaled
        
        return int(self.classifier.predict(X_processed)[0])
    
    def predict_multi_digit(self, image_path):
        """
        预测图片中的多位数字
        自动分割图像中的每个数字并逐个识别
        """
        if not self.is_trained:
            raise ValueError("请先训练模型或加载已训练的模型")
        
        img = Image.open(image_path).convert('L')
        img_array = np.array(img, dtype=np.float64)
        
        # 反转颜色
        img_array = 255 - img_array
        
        # 自适应阈值二值化
        non_zero = img_array[img_array > 10]
        if len(non_zero) > 0:
            threshold = max(15, np.percentile(non_zero, 20))
        else:
            threshold = 15
        
        binary = (img_array >= threshold).astype(np.uint8)
        
        # 膨胀以连接断开的笔画
        struct = ndimage.generate_binary_structure(2, 1)
        binary = ndimage.binary_dilation(binary, struct, iterations=2).astype(np.uint8)
        
        # 使用连通组件分析找到每个数字
        labeled, num_features = ndimage.label(binary)
        
        if num_features == 0:
            return ""
        
        # 获取每个数字区域的边界框
        slices = ndimage.find_objects(labeled)
        
        # 按x坐标排序（从左到右）
        digit_regions = []
        for i, s in enumerate(slices):
            if s is not None:
                y_slice, x_slice = s
                # 计算区域大小，过滤掉太小的噪点
                height = y_slice.stop - y_slice.start
                width = x_slice.stop - x_slice.start
                area = height * width
                
                # 过滤太小的区域（噪点）
                min_area = (img_array.shape[0] * img_array.shape[1]) * 0.005
                if area >= min_area:
                    digit_regions.append({
                        'slice': s,
                        'x_start': x_slice.start,
                        'label': i + 1
                    })
        
        # 按x坐标排序
        digit_regions.sort(key=lambda x: x['x_start'])
        
        # 识别每个数字
        results = []
        import tempfile
        
        for idx, region in enumerate(digit_regions):
            y_slice, x_slice = region['slice']
            
            # 从原始图像（未反转）提取数字区域，保存为临时文件
            # 重新读取原图
            orig_img = Image.open(image_path).convert('L')
            orig_array = np.array(orig_img)
            
            # 提取该区域，添加边距
            pad = 20
            y_start = max(0, y_slice.start - pad)
            y_end = min(orig_array.shape[0], y_slice.stop + pad)
            x_start = max(0, x_slice.start - pad)
            x_end = min(orig_array.shape[1], x_slice.stop + pad)
            
            digit_region = orig_array[y_start:y_end, x_start:x_end]
            
            # 保存为临时图片
            temp_path = os.path.join(tempfile.gettempdir(), f'digit_{idx}.png')
            Image.fromarray(digit_region).save(temp_path)
            
            # 使用与单张图片完全相同的预处理流程
            X = self.preprocess_image(temp_path).reshape(1, -1)
            X_scaled = self.scaler.transform(X)
            if self.use_pca:
                X_processed = self.pca.transform(X_scaled)
            else:
                X_processed = X_scaled
            
            prediction = int(self.classifier.predict(X_processed)[0])
            results.append(str(prediction))
            
            # 清理临时文件
            try:
                os.remove(temp_path)
            except:
                pass
        
        return ''.join(results)
    
    def save_model(self, filepath='mnist_model.pkl'):
        """保存模型"""
        model_data = {
            'classifier': self.classifier,
            'scaler': self.scaler,
            'pca': self.pca,
            'use_pca': self.use_pca,
            'n_components': self.n_components
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"模型已保存: {filepath}")
    
    def load_model(self, filepath='mnist_model.pkl'):
        """加载模型"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.classifier = model_data['classifier']
        self.scaler = model_data['scaler']
        self.pca = model_data['pca']
        self.use_pca = model_data['use_pca']
        self.n_components = model_data['n_components']
        self.is_trained = True
        print(f"模型已加载: {filepath}")


def train_mnist_model():
    """训练MNIST模型"""
    print("=" * 50)
    print("  MNIST手写数字识别 - 28x28像素")
    print("=" * 50)
    
    recognizer = MNISTRecognizer(use_pca=True, n_components=50)
    recognizer.load_data(sample_size=10000)  # 使用10000样本，约2-3分钟训练
    recognizer.train(classifier_type='svm')
    recognizer.save_model('mnist_model.pkl')
    
    return recognizer


def predict_image(image_path, multi=False):
    """使用训练好的MNIST模型预测"""
    if not os.path.exists('mnist_model.pkl'):
        print("MNIST模型不存在，请先运行: python mnist_recognition.py")
        return None
    
    recognizer = MNISTRecognizer()
    recognizer.load_model('mnist_model.pkl')
    
    if multi:
        result = recognizer.predict_multi_digit(image_path)
        print(f"多位数预测结果: {result}")
    else:
        result = recognizer.predict(image_path)
        print(f"预测结果: {result}")
    return result


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # 检查是否是多位数模式
        multi_mode = False
        image_path = sys.argv[1]
        
        if sys.argv[1] == '-m' or sys.argv[1] == '--multi':
            multi_mode = True
            if len(sys.argv) > 2:
                image_path = sys.argv[2]
            else:
                print("用法: python mnist_recognition.py -m <图片路径>")
                sys.exit(1)
        
        if os.path.exists(image_path):
            predict_image(image_path, multi=multi_mode)
        else:
            print(f"文件不存在: {image_path}")
    else:
        # 训练模式
        train_mnist_model()
        
        # 如果有测试图片，进行测试
        if os.path.exists('number001.png'):
            print("\n测试 number001.png:")
            predict_image('number001.png')
