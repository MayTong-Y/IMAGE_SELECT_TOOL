import scipy.io
import numpy as np
from improved_extractor import ImprovedExtractor

def test_improved_extractor():
    """测试改进版的特征提取器"""
    print("=== 测试改进版的特征提取器 ===\n")
    
    # 读取mat文件
    print("正在读取 matlab.mat 文件...")
    mat_data = scipy.io.loadmat(r'C:\Users\郢\Desktop\matlab.mat')
    
    # 获取图像数据
    if 'n' in mat_data:
        images_data = mat_data['n']
        total_images = images_data.shape[2]
        print(f"✓ 成功读取 {total_images} 张图片\n")
    else:
        print("✗ 未找到图像数据")
        return
    
    # 创建特征提取器
    extractor = ImprovedExtractor()
    
    # 测试代表性图片
    print("选择代表性图片进行测试...")
    
    # 开头的3张坏图
    bad_start_indices = [0, 1, 2]
    # 中间的3张好图
    good_middle_indices = [total_images // 2 - 1, total_images // 2, total_images // 2 + 1]
    # 结尾的3张坏图
    bad_end_indices = [total_images - 3, total_images - 2, total_images - 1]
    
    print(f"\n测试图片：")
    print(f"  - 开头坏图：{[i+1 for i in bad_start_indices]}")
    print(f"  - 中间好图：{[i+1 for i in good_middle_indices]}")
    print(f"  - 结尾坏图：{[i+1 for i in bad_end_indices]}")
    
    print("\n" + "="*80)
    
    # 测试每张图片
    results = []
    
    for idx in bad_start_indices + good_middle_indices + bad_end_indices:
        img_data = images_data[:, :, idx]
        
        print(f"\n正在处理图片 #{idx+1}...")
        
        # 提取特征
        features = extractor.extract_features(img_data)
        
        # 预测质量
        prediction, confidence, _ = extractor.predict_quality(features)
        
        # 计算质量分数
        quality_score = extractor.calculate_quality_score(features)
        
        # 判断实际类别
        if idx in bad_start_indices or idx in bad_end_indices:
            actual = 'bad'
        else:
            actual = 'good'
        
        # 记录结果
        result = {
            'image_number': idx + 1,
            'actual': actual,
            'prediction': prediction,
            'confidence': confidence,
            'quality_score': quality_score,
            'features': features
        }
        results.append(result)
        
        # 显示结果
        print(f"  预测: {prediction.upper()}, 置信度: {confidence:.2f}, 质量分数: {quality_score:.2f}")
        print(f"  边缘密度: {features.get('edge_density', 0):.4f}")
        print(f"  条纹噪声: {features.get('stripe_noise', 0):.2f}")
        print(f"  随机噪声: {features.get('random_noise', 0):.2f}")
        print(f"  条纹方向一致性: {features.get('stripe_direction_consistency', 0):.2f}")
        print(f"  细胞核圆度: {features.get('nucleus_circularity', 0):.2f}")
        print(f"  细胞核亮度均匀性: {features.get('nucleus_intensity_uniformity', 0):.2f}")
        print(f"  轮廓完整性: {features.get('contour_completeness', 0):.2f}")
        print(f"  背景均匀性: {features.get('background_uniformity', 0):.2f}")
        
        # 判断是否正确
        if prediction == actual:
            print(f"  ✓ 预测正确")
        else:
            print(f"  ✗ 预测错误")
    
    # 统计结果
    print("\n" + "="*80)
    print("=== 统计结果 ===")
    
    correct = sum(1 for r in results if r['prediction'] == r['actual'])
    total = len(results)
    accuracy = correct / total if total > 0 else 0
    
    print(f"\n准确率: {accuracy*100:.1f}% ({correct}/{total})")
    
    # 按类别统计
    bad_images = [r for r in results if r['actual'] == 'bad']
    good_images = [r for r in results if r['actual'] == 'good']
    
    bad_correct = sum(1 for r in bad_images if r['prediction'] == 'bad')
    good_correct = sum(1 for r in good_images if r['prediction'] == 'good')
    
    print(f"  - 坏图片准确率: {bad_correct/len(bad_images)*100:.1f}% ({bad_correct}/{len(bad_images)})")
    print(f"  - 好图片准确率: {good_correct/len(good_images)*100:.1f}% ({good_correct}/{len(good_images)})")
    
    # 分析特征差异
    print("\n=== 特征分析 ===")
    
    bad_edge_density = [r['features'].get('edge_density', 0) for r in bad_images]
    good_edge_density = [r['features'].get('edge_density', 0) for r in good_images]
    
    bad_stripe = [r['features'].get('stripe_noise', 0) for r in bad_images]
    good_stripe = [r['features'].get('stripe_noise', 0) for r in good_images]
    
    bad_random = [r['features'].get('random_noise', 0) for r in bad_images]
    good_random = [r['features'].get('random_noise', 0) for r in good_images]
    
    bad_nucleus_circularity = [r['features'].get('nucleus_circularity', 0) for r in bad_images]
    good_nucleus_circularity = [r['features'].get('nucleus_circularity', 0) for r in good_images]
    
    bad_background = [r['features'].get('background_uniformity', 0) for r in bad_images]
    good_background = [r['features'].get('background_uniformity', 0) for r in good_images]
    
    bad_quality = [r['quality_score'] for r in bad_images]
    good_quality = [r['quality_score'] for r in good_images]
    
    print(f"\n边缘密度（越小越好）：")
    print(f"  - 坏图片平均: {np.mean(bad_edge_density):.4f}")
    print(f"  - 好图片平均: {np.mean(good_edge_density):.4f}")
    print(f"  - 差异: {np.mean(bad_edge_density) - np.mean(good_edge_density):.4f}")
    
    print(f"\n条纹噪声（越接近1.07越好）：")
    print(f"  - 坏图片平均: {np.mean(bad_stripe):.2f}")
    print(f"  - 好图片平均: {np.mean(good_stripe):.2f}")
    print(f"  - 差异: {np.mean(bad_stripe) - np.mean(good_stripe):.2f}")
    
    print(f"\n随机噪声（越小越好）：")
    print(f"  - 坏图片平均: {np.mean(bad_random):.2f}")
    print(f"  - 好图片平均: {np.mean(good_random):.2f}")
    print(f"  - 差异: {np.mean(bad_random) - np.mean(good_random):.2f}")
    
    print(f"\n细胞核圆度（越大越好）：")
    print(f"  - 坏图片平均: {np.mean(bad_nucleus_circularity):.2f}")
    print(f"  - 好图片平均: {np.mean(good_nucleus_circularity):.2f}")
    print(f"  - 差异: {np.mean(good_nucleus_circularity) - np.mean(bad_nucleus_circularity):.2f}")
    
    print(f"\n背景均匀性（越大越好）：")
    print(f"  - 坏图片平均: {np.mean(bad_background):.2f}")
    print(f"  - 好图片平均: {np.mean(good_background):.2f}")
    print(f"  - 差异: {np.mean(good_background) - np.mean(bad_background):.2f}")
    
    print(f"\n质量分数（越大越好）：")
    print(f"  - 坏图片平均: {np.mean(bad_quality):.2f}")
    print(f"  - 好图片平均: {np.mean(good_quality):.2f}")
    print(f"  - 差异: {np.mean(good_quality) - np.mean(bad_quality):.2f}")
    
    print("\n" + "="*80)
    print("✓ 测试完成")
    
    # 保存结果
    import json
    with open(r'C:\Users\郢\Desktop\improved_test_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("✓ 结果已保存到桌面: improved_test_results.json")

if __name__ == "__main__":
    test_improved_extractor()
