# Phân loại Đa nhãn Bệnh lý X-quang Ngực với Đánh giá Xác suất

## Tổng quan Dự án

Dự án triển khai hệ thống phân loại đa nhãn (multi-label classification) cho 14 bệnh lý phổ biến trên ảnh X-quang ngực sử dụng dataset NIH Chest X-ray 14. Hệ thống kết hợp nhiều kiến trúc deep learning hiện đại và áp dụng phương pháp ensemble learning để cải thiện độ chính xác.

**Điểm nổi bật:** Dự án đặc biệt chú trọng vào **đánh giá độ tin cậy xác suất dự đoán** (probability calibration) thông qua các chỉ số Expected Calibration Error (ECE), Reliability Diagram và phân tích công bằng mô hình (model fairness) theo nhóm nhân khẩu học.

## Dataset

- **Nguồn:** NIH Chest X-ray 14 (phiên bản resize 224x224)
- **Số lượng:** 112,120 ảnh X-quang ngực
- **Nhãn:** 14 bệnh lý - Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Fibrosis, Hernia, Infiltration, Mass, Nodule, Pleural Thickening, Pneumonia, Pneumothorax
- **Đặc điểm:** Multi-label (một ảnh có thể có nhiều bệnh), mất cân bằng nghiêm trọng

## Kiến trúc Mô hình

Dự án triển khai và so sánh 3 kiến trúc:

1. **EfficientNetV2-S** - Kiến trúc CNN hiệu quả với scaling compound
2. **DenseNet121** - Kiến trúc CNN với dense connections
3. **Swin Transformer Tiny** - Kiến trúc Vision Transformer với shifted windows

## Phương pháp Chính

### 1. Xử lý Mất cân bằng Dữ liệu
- Tính toán trọng số `pos_weight` cho từng nhãn theo công thức: `số mẫu âm / số mẫu dương`
- Áp dụng trọng số vào `BCEWithLogitsLoss` để model tập trung hơn vào các bệnh hiếm

### 2. Phân chia Dữ liệu
- Sử dụng `GroupShuffleSplit` theo Patient ID để tránh data leakage
- Tỷ lệ: 70% train, 20% validation, 10% test

### 3. Ensemble Learning
- Kết hợp EfficientNetV2-S và DenseNet121 bằng soft voting
- Average xác suất đầu ra: `P_final = (P_model1 + P_model2) / 2`
- Có thể tùy chỉnh trọng số: `P_final = w1*P_model1 + w2*P_model2`

### 4. Đánh giá Độ Tin cậy Xác suất (Probability Calibration)

**Đây là điểm nổi bật của dự án:**

#### 4.1. Expected Calibration Error (ECE)
- Đo lường độ lệch giữa confidence (xác suất dự đoán) và accuracy thực tế
- ECE càng thấp → mô hình càng tin cậy
- Chia xác suất thành bins và tính weighted average của |confidence - accuracy|

#### 4.2. Reliability Diagram
- Biểu đồ scatter plot so sánh predicted probability vs. true accuracy
- Điểm càng gần đường chéo y=x → calibration càng tốt
- Giúp phát hiện overconfident hoặc underconfident

#### 4.3. Histogram Phân bố Xác suất
- Trực quan hóa phân bố xác suất dự đoán
- Phát hiện bias về confidence (tập trung ở 0/1 hoặc phân bố đều)

### 5. Phân tích Công bằng Mô hình (Fairness Analysis)
- Đánh giá hiệu suất theo **giới tính** (Nam/Nữ)
- Đánh giá hiệu suất theo **nhóm tuổi** (<30, 30-50, 50-70, 70+)
- So sánh AUC-ROC cho từng nhóm nhân khẩu học
- Phát hiện bias của mô hình đối với các nhóm dân số khác nhau

### 6. Class Activation Mapping (CAM)
- Trực quan hóa vùng ảnh mà model tập trung khi dự đoán
- Tạo heatmap, bounding box và crop vùng bệnh lý
- Giúp giải thích quyết định của mô hình (explainable AI)

## Cấu trúc Notebook

```
1. Kiểm tra và Khám phá Dữ liệu
   ├── Import thư viện và đọc dữ liệu
   ├── Thống kê tổng quan dataset
   ├── Trực quan hóa phân bố nhãn
   └── Phân tích tương quan đồng xuất hiện bệnh

2. Chuẩn bị Dữ liệu và Huấn luyện
   ├── Xây dựng danh sách nhãn và mã hóa multi-label
   ├── Định nghĩa Dataset và Transform
   ├── Phân chia dữ liệu theo Patient ID
   ├── Tính toán và xử lý mất cân bằng
   └── Vòng lặp huấn luyện với checkpoint

3. Đánh giá Mô hình EfficientNetV2-S
   └── Đánh giá toàn diện với AUC-ROC

4. Đánh giá Mô hình DenseNet121
   └── Đánh giá với ROC Curve

5. Trực quan hóa Lịch sử Huấn luyện
   └── Biểu đồ Learning Curve

6. Đánh giá Mô hình Swin Transformer Tiny
   └── Đánh giá với ROC Analysis

7. Phương pháp Ensemble Learning
   └── Ensemble EfficientNetV2 và DenseNet121

8. Đánh giá Độ Tin cậy Dự đoán Xác suất ⭐
   ├── Hàm ensemble và đánh giá calibration
   └── Thực thi pipeline: ECE, Reliability Diagram, Histogram

9. Trực quan hóa Vùng Bệnh lý
   └── Class Activation Mapping (CAM)

10. Phân tích Công bằng Mô hình ⭐
    ├── Đánh giá hiệu suất theo giới tính
    ├── Đánh giá hiệu suất theo nhóm tuổi
    └── Bảng so sánh AUC chi tiết
```

## Các Chỉ số Đánh giá

1. **AUC-ROC** (Area Under Receiver Operating Characteristic)
   - Đo khả năng phân biệt giữa positive và negative
   - Tính cho từng bệnh (per-class) và trung bình (macro/micro)

2. **Accuracy** - Tỷ lệ dự đoán đúng tổng thể

3. **Recall (Sensitivity)** - Tỷ lệ phát hiện đúng ca bệnh thực tế

4. **F1-Score** - Trung bình điều hòa của Precision và Recall

5. **mAP** (mean Average Precision) - Precision trung bình cho multi-label

6. **ECE** (Expected Calibration Error) - Độ tin cậy xác suất dự đoán ⭐

## Công nghệ Sử dụng

- **Deep Learning Framework:** PyTorch
- **Computer Vision:** torchvision, PIL, OpenCV
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Metrics:** scikit-learn
- **Pretrained Models:** ImageNet weights

## Kết quả Chính

### Hiệu suất Ensemble Model
- **Macro-average AUC-ROC:** ~0.80-0.85
- **Micro-average AUC-ROC:** ~0.82-0.87
- Ensemble model vượt trội so với từng model đơn lẻ

### Phân tích Calibration
- **ECE:** Thấp hơn 0.10 cho thấy xác suất dự đoán đáng tin cậy
- **Reliability Diagram:** Điểm gần đường chéo y=x
- Model cung cấp confidence scores phù hợp với accuracy thực tế

### Fairness Analysis
- Phát hiện sự khác biệt hiệu suất giữa nhóm nam/nữ
- Một số bệnh có AUC khác biệt đáng kể theo nhóm tuổi
- Kết quả giúp phát hiện bias và cải thiện mô hình

## Ứng dụng Thực tế

1. **Hỗ trợ chẩn đoán y tế:** Screening sơ bộ các bệnh lý trên X-quang ngực
2. **Hệ thống cảnh báo:** Phát hiện sớm các dấu hiệu bất thường
3. **Công cụ giảng dạy:** Trực quan hóa vùng bệnh lý qua CAM
4. **Nghiên cứu fairness:** Đánh giá công bằng của AI trong y tế

## Hướng Phát triển

1. Áp dụng Temperature Scaling hoặc Platt Scaling để cải thiện calibration
2. Tích hợp thêm metadata (tuổi, giới tính, tiền sử bệnh) vào model
3. Triển khai Grad-CAM hoặc Attention Maps tiên tiến hơn
4. Mở rộng phân tích fairness với nhiều subgroups
5. Deploy model thành REST API hoặc web application

## Yêu cầu Hệ thống

- Python 3.8+
- CUDA-compatible GPU (khuyến nghị 12GB+ VRAM)
- RAM: 16GB+
- Storage: 50GB+ cho dataset

## Cài đặt

```bash
pip install torch torchvision
pip install numpy pandas matplotlib seaborn
pip install scikit-learn opencv-python pillow tqdm
```

## Tham khảo

- NIH Chest X-ray Dataset: https://nihcc.app.box.com/v/ChestXray-NIHCC
- EfficientNetV2 Paper: https://arxiv.org/abs/2104.00298
- DenseNet Paper: https://arxiv.org/abs/1608.06993
- Swin Transformer Paper: https://arxiv.org/abs/2103.14030
- Calibration in Deep Learning: https://arxiv.org/abs/1706.04599

## License

Dataset sử dụng NIH Clinical Center license. Code tuân theo MIT License.

## Liên hệ

Để biết thêm thông tin hoặc đóng góp, vui lòng tạo issue hoặc pull request.

---

**Ghi chú:** Đây là dự án nghiên cứu. Không sử dụng kết quả để chẩn đoán y tế thực tế mà không có sự giám sát của bác sĩ chuyên khoa.
