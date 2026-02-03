import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops

class ImprovedExtractor:
    """改进版的特征提取器 - 基于大语言模型反馈优化"""
    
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
        
        # 条纹方向一致性（新增特征）
        features['stripe_direction_consistency'] = self._calculate_stripe_direction(gray)
        
        # ========== 4. 纹理特征 ==========
        glcm = graycomatrix(gray, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                          levels=256, symmetric=True, normed=True)
        contrast = graycoprops(glcm, 'contrast')[0]
        homogeneity = graycoprops(glcm, 'homogeneity')[0]
        energy = graycoprops(glcm, 'energy')[0]
        
        features['texture_contrast'] = float(np.mean(contrast))
        features['texture_homogeneity'] = float(np.mean(homogeneity))
        features['texture_energy'] = float(np.mean(energy))
        
        # ========== 5. 细胞结构特征（新增！） ==========
        cell_features = self._extract_cell_structure_features(gray)
        features.update(cell_features)
        
        # ========== 6. 背景均匀性（新增！） ==========
        features['background_uniformity'] = self._calculate_background_uniformity(gray)
        
        return features
    
    def _calculate_stripe_direction(self, gray):
        """计算条纹方向一致性"""
        # 使用Gabor滤波器检测不同方向的条纹
        kernel_size = 21
        sigma = 5
        theta_values = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        responses = []
        for theta in theta_values:
            kernel = cv2.getGaborKernel((kernel_size, kernel_size), sigma, theta, 
                                       lambd=10, gamma=0.5, psi=0, ktype=cv2.CV_32F)
            response = cv2.filter2D(gray.astype(np.float32), -1, kernel)
            responses.append(np.abs(response).mean())
        
        # 计算响应的方差，方差越小表示方向越一致
        direction_consistency = 1.0 / (1.0 + np.var(responses))
        return float(direction_consistency)
    
    def _extract_cell_structure_features(self, gray):
        """提取细胞结构特征"""
        features = {}
        
        # 自适应阈值分割
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 11, 2)
        
        # 标记连通区域
        labeled = label(binary)
        regions = regionprops(labeled, intensity_image=gray)
        
        if len(regions) > 0:
            # 过滤掉太小的区域（噪声）
            valid_regions = [r for r in regions if r.area > 50]
            
            if len(valid_regions) > 0:
                # 细胞核圆度
                circularities = [4 * np.pi * r.area / (r.perimeter ** 2) for r in valid_regions]
                features['nucleus_circularity'] = float(np.mean(circularities))
                features['nucleus_circularity_std'] = float(np.std(circularities))
                
                # 细胞核面积
                areas = [r.area for r in valid_regions]
                features['nucleus_area_mean'] = float(np.mean(areas))
                features['nucleus_area_std'] = float(np.std(areas))
                
                # 细胞核亮度均匀性
                intensities = [r.image_intensity.mean() for r in valid_regions]
                features['nucleus_intensity_uniformity'] = float(1.0 / (1.0 + np.std(intensities)))
                
                # 轮廓完整性
                perimeters = [r.perimeter for r in valid_regions]
                areas = [r.area for r in valid_regions]
                compactness = [p**2 / (4 * np.pi * a) for p, a in zip(perimeters, areas)]
                features['contour_completeness'] = float(1.0 / (1.0 + np.mean(compactness)))
                
                features['cell_count'] = len(valid_regions)
            else:
                # 如果没有找到有效区域，设置默认值
                features['nucleus_circularity'] = 0.0
                features['nucleus_circularity_std'] = 0.0
                features['nucleus_area_mean'] = 0.0
                features['nucleus_area_std'] = 0.0
                features['nucleus_intensity_uniformity'] = 0.0
                features['contour_completeness'] = 0.0
                features['cell_count'] = 0
        else:
            # 如果没有找到任何区域，设置默认值
            features['nucleus_circularity'] = 0.0
            features['nucleus_circularity_std'] = 0.0
            features['nucleus_area_mean'] = 0.0
            features['nucleus_area_std'] = 0.0
            features['nucleus_intensity_uniformity'] = 0.0
            features['contour_completeness'] = 0.0
            features['cell_count'] = 0
        
        return features
    
    def _calculate_background_uniformity(self, gray):
        """计算背景均匀性"""
        # 使用形态学开运算去除细胞，只保留背景
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        background = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        
        # 计算背景的标准差，标准差越小表示背景越均匀
        background_std = np.std(background)
        uniformity = 1.0 / (1.0 + background_std)
        
        return float(uniformity)
    
    def calculate_quality_score(self, features):
        """
        基于大语言模型反馈优化后的质量分数计算
        
        权重调整：
        - 边缘特征：55%（从60%降低）
        - 噪声特征：35%（从30%提高）
        - 纹理特征：5%（从10%降低）
        - 细胞结构特征：5%（新增）
        """
        # 边缘分数（值越小越好）
        edge_score = (
            features.get('edge_density', 0) * 0.5 +
            features.get('edge_strength', 0) / 100.0 * 0.3 +
            features.get('edge_clarity', 0) / 100.0 * 0.2
        )
        
        # 噪声分数（值越小越好）
        noise_score = (
            (features.get('stripe_noise', 1.0) - 1.07) / 0.2 * 0.5 +
            (features.get('random_noise', 0) - 1.4) / 6.0 * 0.4 +
            (1.0 - features.get('stripe_direction_consistency', 1.0)) * 0.1
        )
        noise_score = max(noise_score, 0)
        
        # 纹理分数（值越小越好）
        texture_score = features.get('texture_energy', 0) / 0.2
        
        # 细胞结构分数（值越大越好）
        cell_structure_score = (
            features.get('nucleus_circularity', 0) * 0.3 +
            features.get('nucleus_intensity_uniformity', 0) * 0.3 +
            features.get('contour_completeness', 0) * 0.2 +
            features.get('background_uniformity', 0) * 0.2
        )
        
        # 计算总分
        total_score = (
            (1.0 - min(edge_score / 0.3, 1.0)) * 0.55 +    # 边缘分数（55%）
            (1.0 - min(noise_score / 1.0, 1.0)) * 0.35 +     # 噪声分数（35%）
            (1.0 - min(texture_score / 1.0, 1.0)) * 0.05 +    # 纹理分数（5%）
            cell_structure_score * 0.05                         # 细胞结构分数（5%）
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
