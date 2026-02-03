import streamlit as st
import numpy as np
from PIL import Image
import scipy.io
import sys
import os
import pandas as pd
import io

st.set_page_config(
    page_title="细胞图片质量分析工具",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 细胞图片质量分析工具")
st.markdown("---")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_driven_version.data_driven_extractor import DataDrivenExtractor
from improved_version.improved_extractor import ImprovedExtractor

def extract_images_from_mat(mat_file):
    """从MAT文件中提取所有图片"""
    try:
        mat_data = scipy.io.loadmat(mat_file)
        if 'n' in mat_data:
            img_data = mat_data['n']
            images = []
            
            if len(img_data.shape) == 3:
                num_images = img_data.shape[2]
                for i in range(num_images):
                    img = img_data[:, :, i]
                    images.append(img)
            else:
                images.append(img_data)
            
            return images
        else:
            st.error("MAT文件格式不正确，找不到'n'变量")
            return []
    except Exception as e:
        st.error(f"读取MAT文件失败: {str(e)}")
        return []

def normalize_image(img_data):
    """归一化图片数据到0-255范围"""
    if np.iscomplexobj(img_data):
        img_data = np.abs(img_data)
    
    if img_data.dtype != np.uint8:
        img_min = np.min(img_data)
        img_max = np.max(img_data)
        
        if img_max > img_min:
            img_data = (img_data - img_min) / (img_max - img_min) * 255
        else:
            img_data = np.zeros_like(img_data)
        
        img_data = img_data.astype(np.uint8)
    
    return img_data

def export_as_mat(images, correction_data):
    """导出为MAT文件"""
    try:
        if len(images) == 1:
            export_data = images[0]
        else:
            export_data = np.stack(images, axis=2)
        
        scipy.io.savemat('filtered_images.mat', {'n': export_data}, do_compression=True)
        
        with open('filtered_images.mat', 'rb') as f:
            st.download_button(
                label="📥 下载MAT文件",
                data=f,
                file_name='filtered_images.mat',
                mime='application/octet-stream'
            )
        
        st.success("✅ MAT文件已生成，点击上方按钮下载")
    except Exception as e:
        st.error(f"导出MAT文件失败: {str(e)}")

def export_as_png(images, correction_data):
    """导出为单独的PNG图片"""
    try:
        import zipfile
        
        zip_buffer = io.BytesIO()
        
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for idx, img in enumerate(images):
                img_normalized = normalize_image(img)
                img_pil = Image.fromarray(img_normalized)
                
                img_buffer = io.BytesIO()
                img_pil.save(img_buffer, format='PNG')
                img_buffer.seek(0)
                
                zip_file.writestr(f'image_{idx + 1}.png', img_buffer.getvalue())
        
        zip_buffer.seek(0)
        
        st.download_button(
            label="📥 下载PNG图片包",
            data=zip_buffer,
            file_name='filtered_images.zip',
            mime='application/zip'
        )
        
        st.success(f"✅ 已打包 {len(images)} 张PNG图片，点击上方按钮下载")
    except Exception as e:
        st.error(f"导出PNG图片失败: {str(e)}")

def export_correction_csv(correction_data):
    """导出修正记录CSV"""
    try:
        csv_buffer = io.StringIO()
        df = pd.DataFrame(correction_data)
        df.to_csv(csv_buffer, index=False, encoding='utf-8-sig')
        csv_buffer.seek(0)
        
        st.download_button(
            label="📥 下载修正记录CSV",
            data=csv_buffer.getvalue().encode('utf-8-sig'),
            file_name='correction_record.csv',
            mime='text/csv'
        )
        
        st.success(f"✅ 已生成 {len(correction_data)} 条修正记录，点击上方按钮下载")
    except Exception as e:
        st.error(f"导出CSV失败: {str(e)}")

def analyze_image(img_data, extractor):
    """分析单张图片"""
    try:
        features = extractor.extract_features(img_data)
        prediction, confidence, _ = extractor.predict_quality(features)
        quality_score = extractor.calculate_quality_score(features)
        return prediction, confidence, quality_score
    except Exception as e:
        st.error(f"分析图片失败: {str(e)}")
        return 'uncertain', 0.0, 0.0

def get_color_for_prediction(prediction):
    """根据预测结果返回颜色"""
    if prediction == 'good':
        return '#4CAF50'
    elif prediction == 'bad':
        return '#F44336'
    else:
        return '#FF9800'

def get_status_text(prediction):
    """根据预测结果返回状态文本"""
    if prediction == 'good':
        return '✅ 好'
    elif prediction == 'bad':
        return '❌ 坏'
    else:
        return '⚠️ 不确定'

def main():
    st.sidebar.title("⚙️ 设置")
    
    version = st.sidebar.selectbox(
        "选择分析版本",
        ["数据驱动版", "改进版"],
        index=0
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 使用说明")
    st.sidebar.markdown("""
    **✅ 合格区**: AI判断为好的图片，默认选中
    
    **⚠️ 存疑区**: AI不确定的图片，需要您手动选择通过或淘汰
    
    **❌ 淘汰区**: AI判断为坏的图片，默认不选中
    """)
    
    uploaded_file = st.file_uploader(
        "上传MAT文件",
        type=['mat'],
        help="支持包含多张图片的MAT文件"
    )
    
    if uploaded_file is not None:
        st.session_state.uploaded_file = uploaded_file
        
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        if 'images' not in st.session_state or st.session_state.get('last_file') != uploaded_file.name:
            st.session_state.images = extract_images_from_mat(temp_path)
            st.session_state.last_file = uploaded_file.name
            st.session_state.predictions = ['uncertain'] * len(st.session_state.images)
            st.session_state.confidences = [0.0] * len(st.session_state.images)
            st.session_state.quality_scores = [0.0] * len(st.session_state.images)
            st.session_state.good_selected = [True] * len(st.session_state.images)
            st.session_state.uncertain_choice = ['淘汰'] * len(st.session_state.images)
            st.session_state.bad_selected = [False] * len(st.session_state.images)
        
        images = st.session_state.images
        
        if len(images) == 0:
            st.error("未能从MAT文件中提取到图片")
            return
        
        st.success(f"✅ 成功加载 {len(images)} 张图片")
        st.markdown("---")
        
        extractor = DataDrivenExtractor() if version == "数据驱动版" else ImprovedExtractor()
        
        if st.button("🔄 开始AI分析"):
            with st.spinner("正在分析图片..."):
                for idx, img in enumerate(images):
                    prediction, confidence, quality_score = analyze_image(img, extractor)
                    st.session_state.predictions[idx] = prediction
                    st.session_state.confidences[idx] = confidence
                    st.session_state.quality_scores[idx] = quality_score
                    
                    if prediction == 'good':
                        st.session_state.good_selected[idx] = True
                    elif prediction == 'uncertain':
                        st.session_state.uncertain_choice[idx] = '淘汰'
                    else:
                        st.session_state.bad_selected[idx] = False
        
        good_indices = [i for i, p in enumerate(st.session_state.predictions) if p == 'good']
        uncertain_indices = [i for i, p in enumerate(st.session_state.predictions) if p == 'uncertain']
        bad_indices = [i for i, p in enumerate(st.session_state.predictions) if p == 'bad']
        
        tab1, tab2, tab3 = st.tabs(["✅ 合格区", "⚠️ 存疑区", "❌ 淘汰区"])
        
        with tab1:
            st.subheader(f"✅ 合格区 ({len(good_indices)} 张)")
            st.info("AI判断为好的图片，默认选中。取消勾选表示这张图其实是坏的。")
            
            if good_indices:
                cols_per_row = 5
                for i in range(0, len(good_indices), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        idx = i + j
                        if idx < len(good_indices):
                            img_idx = good_indices[idx]
                            with col:
                                img = Image.fromarray(normalize_image(images[img_idx]))
                                st.image(img, use_container_width=True)
                                
                                selected = st.checkbox(
                                    f"图片 {img_idx + 1}",
                                    value=st.session_state.good_selected[img_idx],
                                    key=f"good_{img_idx}"
                                )
                                st.session_state.good_selected[img_idx] = selected
            else:
                st.warning("没有图片被AI判断为好")
        
        with tab2:
            st.subheader(f"⚠️ 存疑区 ({len(uncertain_indices)} 张)")
            st.info("AI不确定的图片，请手动选择通过或淘汰。")
            
            if uncertain_indices:
                cols_per_row = 5
                for i in range(0, len(uncertain_indices), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        idx = i + j
                        if idx < len(uncertain_indices):
                            img_idx = uncertain_indices[idx]
                            with col:
                                img = Image.fromarray(normalize_image(images[img_idx]))
                                st.image(img, use_container_width=True)
                                
                                choice = st.radio(
                                    f"图片 {img_idx + 1}",
                                    ['通过', '淘汰'],
                                    index=0 if st.session_state.uncertain_choice[img_idx] == '通过' else 1,
                                    key=f"uncertain_{img_idx}",
                                    horizontal=True
                                )
                                st.session_state.uncertain_choice[img_idx] = choice
            else:
                st.warning("没有图片被AI判断为不确定")
        
        with tab3:
            st.subheader(f"❌ 淘汰区 ({len(bad_indices)} 张)")
            st.info("AI判断为坏的图片，默认不选中。勾选表示这张图其实是好的（捞回来）。")
            
            if bad_indices:
                cols_per_row = 5
                for i in range(0, len(bad_indices), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        idx = i + j
                        if idx < len(bad_indices):
                            img_idx = bad_indices[idx]
                            with col:
                                img = Image.fromarray(normalize_image(images[img_idx]))
                                st.image(img, use_container_width=True)
                                
                                selected = st.checkbox(
                                    f"图片 {img_idx + 1}",
                                    value=st.session_state.bad_selected[img_idx],
                                    key=f"bad_{img_idx}"
                                )
                                st.session_state.bad_selected[img_idx] = selected
            else:
                st.warning("没有图片被AI判断为坏")
        
        st.markdown("---")
        st.subheader("📊 筛选结果")
        
        selected_good = sum(st.session_state.good_selected[i] for i in good_indices)
        selected_uncertain = sum(1 for i in uncertain_indices if st.session_state.uncertain_choice[i] == '通过')
        selected_bad = sum(st.session_state.bad_selected[i] for i in bad_indices)
        total_selected = selected_good + selected_uncertain + selected_bad
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("总图片数", len(images))
        col2.metric("已选择", total_selected)
        col3.metric("AI判断好", len(good_indices))
        col4.metric("AI判断坏", len(bad_indices))
        
        if st.button("💾 导出筛选结果"):
            selected_images = []
            correction_data = []
            
            for i in good_indices:
                if st.session_state.good_selected[i]:
                    selected_images.append(images[i])
                    correction_data.append({
                        '图片编号': i + 1,
                        'AI判断': 'Good',
                        '用户选择': 'Good',
                        '修正类型': '无修正'
                    })
            
            for i in uncertain_indices:
                if st.session_state.uncertain_choice[i] == '通过':
                    selected_images.append(images[i])
                    correction_data.append({
                        '图片编号': i + 1,
                        'AI判断': 'Uncertain',
                        '用户选择': 'Good',
                        '修正类型': '用户选择通过'
                    })
                else:
                    correction_data.append({
                        '图片编号': i + 1,
                        'AI判断': 'Uncertain',
                        '用户选择': 'Bad',
                        '修正类型': '用户选择淘汰'
                    })
            
            for i in bad_indices:
                if st.session_state.bad_selected[i]:
                    selected_images.append(images[i])
                    correction_data.append({
                        '图片编号': i + 1,
                        'AI判断': 'Bad',
                        '用户选择': 'Good',
                        '修正类型': '用户捞回'
                    })
                else:
                    correction_data.append({
                        '图片编号': i + 1,
                        'AI判断': 'Bad',
                        '用户选择': 'Bad',
                        '修正类型': '无修正'
                    })
            
            if selected_images:
                st.success(f"✅ 已选择 {len(selected_images)} 张图片")
                
                export_format = st.radio(
                    "选择导出格式",
                    ["MAT文件", "单独的PNG图片"],
                    horizontal=True
                )
                
                if export_format == "MAT文件":
                    export_as_mat(selected_images, correction_data)
                else:
                    export_as_png(selected_images, correction_data)
                
                st.markdown("---")
                export_correction_csv(correction_data)
            else:
                st.warning("⚠️ 没有选择任何图片")
        
        os.remove(temp_path)

if __name__ == "__main__":
    main()
