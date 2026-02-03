import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops

class DataDrivenExtractor:
    """基于实际数据驱动的特征提取器"""
    
    def __init__(self):
        pass
    
    def extract_features(self, img_data):
        """提取图像特征"""
        # 处理复数数据
        if np.iscomplexobj(img_data):
            img_data = np.abs(img_data)
        
        # 归一化到0-255范围
        if img_data.dtype != np.uint8:
            min_val = np.min(img_data)
            max_val = np.max(img_data)
            if max_val > min_val:
                img_data = (img_data - min_val) / (max_val - min_val) * 255
            img_data = img_data.astype(np.uint8)
        
        # 转换为灰度图
        if len(img_data.shape) == 3:
            gray = cv2.cvtColor(img_data, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_data
        
        features = {}
        
        # ========== 1. 基础特征 ==========
        features['contrast'] = float(np.std(gray))
        features['sharpness'] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        features['brightness'] = float(np.mean(gray))
        
        # ========== 2. 边缘特征（最重要的特征！） ==========
        edges = cv2.Canny(gray, 50, 150)
        features['edge_density'] = float(np.sum(edges > 0) / edges.size)
        features['edge_strength'] = float(np.mean(edges))
        
        # Sobel边缘
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_clarity = float(np.mean(np.sqrt(sobel_x**2 + sobel_y**2)))
        features['edge_clarity'] = edge_clarity
        
        # ========== 3. 噪声特征（第二重要的特征！） ==========
        # 条纹噪声
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        
        h, w = magnitude_spectrum.shape
        horizontal_energy = np.mean(magnitude_spectrum[h//2-10:h//2+10, :])
        vertical_energy = np.mean(magnitude_spectrum[:, w//2-10:w//2+10])
        features['stripe_noise'] = float(horizontal_energy / (vertical_energy + 1e-8))
        
        # 随机噪声
        kernel_size = 5
        kernel = np.ones((kernel_size, kernel_size)) / (kernel_size * kernel_size)
        local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        local_std = np.sqrt(cv2.filter2D((gray.astype(np.float32) - local_mean)**2, -1, kernel))
        features['random_noise'] = float(np.mean(local_std))
        
        # ========== 4. 纹理特征 ==========
        glcm = graycomatrix(gray, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                          levels=256, symmetric=True, normed=True)
        contrast = graycoprops(glcm, 'contrast')[0]
        homogeneity = graycoprops(glcm, 'homogeneity')[0]
        energy = graycoprops(glcm, 'energy')[0]
        
        features['texture_contrast'] = float(np.mean(contrast))
        features['texture_homogeneity'] = float(np.mean(homogeneity))
        features['texture_energy'] = float(np.mean(energy))
        
        return features
    
    def calculate_quality_score(self, features):
        """
        基于实际数据调整后的质量分数计算
        
        实际数据：
        - 好图片：edge_density≈0, edge_strength≈0, edge_clarity≈18, stripe_noise≈1.07, random_noise≈1.4, texture_energy≈0.063
        - 坏图片：edge_density≈0.09-0.24, edge_strength≈23-61, edge_clarity≈47-63, stripe_noise≈1.19-1.25, random_noise≈4.4-6.9, texture_energy≈0.122-0.194
        
        关键发现：
        1. 边缘密度是最重要的特征：好图片≈0，坏图片≈0.09-0.24
        2. 边缘强度：好图片≈0，坏图片≈23-61
        3. 边缘清晰度：好图片≈18，坏图片≈47-63
        4. 条纹噪声：好图片≈1.07，坏图片≈1.19-1.25
        5. 随机噪声：好图片≈1.4，坏图片≈4.4-6.9
        6. 纹理能量：好图片≈0.063，坏图片≈0.122-0.194（好图片更低！）
        """
        # 边缘分数（值越小越好）
        # 根据实际数据：好图片edge_density≈0，坏图片≈0.09-0.24
        edge_score = (
            features.get('edge_density', 0) * 0.5 +           # 边缘密度（50%）
            features.get('edge_strength', 0) / 100.0 * 0.3 +  # 边缘强度（30%）
            features.get('edge_clarity', 0) / 100.0 * 0.2     # 边缘清晰度（20%）
        )
        
        # 噪声分数（值越小越好）
        # 根据实际数据：好图片stripe_noise≈1.07，坏图片≈1.19-1.25
        # 根据实际数据：好图片random_noise≈1.4，坏图片≈4.4-6.9
        noise_score = (
            (features.get('stripe_noise', 1.0) - 1.07) / 0.2 * 0.4 +  # 条纹噪声偏离1.07的程度（40%）
            (features.get('random_noise', 0) - 1.4) / 6.0 * 0.6       # 随机噪声偏离1.4的程度（60%）
        )
        noise_score = max(noise_score, 0)  # 确保非负
        
        # 纹理分数（值越小越好！）
        # 根据实际数据：好图片texture_energy≈0.063，坏图片≈0.122-0.194
        # 好图片的纹理能量更低！
        texture_score = features.get('texture_energy', 0) / 0.2
        
        # 计算总分（边缘、噪声、纹理都是越小越好）
        # 边缘是最重要的（60%），噪声次之（30%），纹理最后（10%）
        total_score = (
            (1.0 - min(edge_score / 0.3, 1.0)) * 0.60 +    # 边缘分数（60%）
            (1.0 - min(noise_score / 1.0, 1.0)) * 0.30 +     # 噪声分数（30%）
            (1.0 - min(texture_score / 1.0, 1.0)) * 0.10      # 纹理分数（10%）
        )
        
        return min(total_score, 1.0)
    
    def predict_quality(self, features):
        """
        基于优化特征预测图像质量
        
        返回: (prediction, confidence, features)
        """
        quality_score = self.calculate_quality_score(features)
        
        # 根据质量分数判断（调整阈值）
        if quality_score >= 0.75:
            prediction = 'good'
            confidence = min(quality_score, 1.0)
        elif quality_score <= 0.55:
            prediction = 'bad'
            confidence = min(1.0 - quality_score, 1.0)
        else:
            prediction = 'uncertain'
            confidence = 0.5
        
        return prediction, confidence, features
