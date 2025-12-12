# 💳 Credit Card Churn Prediction with NumPy

> **Dự án Khoa học dữ liệu: Dự đoán khách hàng rời bỏ (Customer Churn) sử dụng các thuật toán Machine Learning được cài đặt thủ công  bằng thư viện NumPy.**

---
### 👤 Thông tin sinh viên
* **Họ và tên:** Nguyễn Thanh Owen
* **MSSV:** 23127447
* **Môn học:** Lập trình cho khoa học dữ liệu (CSC17104)
* **Github:** https://github.com/thanhowen2005/CSC17104_DSProgramming_Lab02
---

## Mục lục (Table of Contents)

1. [Giới thiệu](#1-giới-thiệu)
2. [Dataset](#2-dataset)
3. [Phương pháp & Thuật toán](#3-method)
4. [Cài đặt (Installation)](#4-installation--setup)
5. [Hướng dẫn sử dụng (Usage)](#5-usage)
6. [Kết quả thực nghiệm](#6-results)
7. [Cấu trúc dự án](#7-project-structure)
8. [Thách thức & Giải pháp](#8-challenges--solutions)
9. [Hướng phát triển](#9-future-improvements)
10. [Tác giả](#10-Acknowledgements)

---

## 1. Giới thiệu
### Mô tả bài toán
Trong lĩnh vực ngân hàng, việc giữ chân khách hàng cũ tiết kiệm chi phí hơn nhiều so với việc tìm kiếm khách hàng mới. Bài toán đặt ra là dự đoán xem một khách hàng có ý định đóng thẻ tín dụng (Churn) hay không dựa trên dữ liệu lịch sử giao dịch và nhân khẩu học.

### Động lực & Ứng dụng
* **Hiểu sâu thuật toán:** Thay vì chỉ sử dụng `scikit-learn`, dự án này tập trung vào việc **tự cài đặt (implement)** các thuật toán nền tảng bằng toán học và đại số tuyến tính với `NumPy`.
* **Ứng dụng:** Giúp ngân hàng chủ động phát hiện khách hàng có nguy cơ rời bỏ để đưa ra các chương trình chăm sóc kịp thời.

### Mục tiêu
1.  Phân tích các yếu tố ảnh hưởng đến quyết định rời bỏ (EDA).
2.  Xây dựng pipeline xử lý dữ liệu chuẩn bằng NumPy.
3.  Cài đặt và so sánh hiệu năng của mô hình tự viết (Logistic Regression, KNN) với thư viện chuẩn Scikit-learn.

---

## 2. Dataset
* **Nguồn dữ liệu:** [Kaggle - Credit Card Customers](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)
* **Kích thước:** ~10,000 dòng, 21 đặc trưng (features).
* **Biến mục tiêu (Target):** `Attrition_Flag` (Existing Customer vs Attrited Customer).
* **Đặc trưng nổi bật:**
    * *Nhân khẩu học:* Customer_Age, Gender, Dependent_count, Education_Level.
    * *Hành vi tài chính:* Total_Trans_Amt (Tổng tiền giao dịch), Total_Revolving_Bal (Dư nợ xoay vòng), Contacts_Count_12_mon (Số lần liên hệ).

---

## 3. Method
Quy trình được chia thành 3 giai đoạn, ưu tiên sử dụng **NumPy** cho các tính toán phức tạp:

### 3.1. Data Pipeline
* **Xử lý thiếu:** Loại bỏ hoặc gán nhãn "Unknown".
* **Encoding:** Chuyển đổi biến phân loại (Categorical) sang dạng số.
* **Normalization (Z-Score):**
    $$z = \frac{x - \mu}{\sigma}$$
    *(Được cài đặt thủ công bằng `np.mean` và `np.std`)*

### 3.2. Thuật toán (Implementation from Scratch)

#### a. Logistic Regression
* **Hàm kích hoạt (Sigmoid):**
    $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
* **Hàm mất mát (Log Loss):**
    $$J(w) = -\frac{1}{m} \sum [y^{(i)}\log(\hat{y}^{(i)}) + (1-y^{(i)})\log(1-\hat{y}^{(i)})]$$
* **Tối ưu hóa:** Sử dụng **Gradient Descent** để cập nhật trọng số $w$.

#### b. K-Nearest Neighbors (KNN)
* **Khoảng cách Euclidean:**
    $$d(p, q) = \sqrt{\sum_{i=1}^{n} (q_i - p_i)^2}$$
* **Kỹ thuật:** Sử dụng **Vectorization** (Broadcasting) của NumPy để tính ma trận khoảng cách giữa tập test và train cùng lúc, thay vì dùng 2 vòng lặp `for` lồng nhau.

---

## 4. Installation & Setup
Yêu cầu Python 3.8+ và thực hiện theo các bước sau:

**Bước 1: Clone dự án**
Tải mã nguồn về máy tính:
```bash
git clone https://github.com/thanhowen2005/CSC17104_DSProgramming_Lab02.git
cd CSC17104_DSProgramming_Lab02
```

**Bước 2: Tạo môi trường ảo**

**Đối với windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Đối với macOS/Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Bước 3: Cài đặt các thư viện cần thiết**
```bash
pip install -r requirements.txt
```

**Bước 4: Khởi chạy Jupyter Notebook**
```bash
jupyter notebook
```
Điều hướng vào thư mục `notebooks` và mở file `01_data_exploration.ipynb` để bắt đầu.

## 5. Usage
Để tái hiện lại kết quả của dự án, vui lòng thực hiện tuần tự các bước sau trong môi trường Jupyter Notebook hoặc VS Code:

**Bước 1: Khám phá dữ liệu (EDA)**
* Mở và chạy file `01_data_exploration.ipynb`.
* **Mục đích:** Xem các biểu đồ phân phối, heatmap tương quan và hiểu rõ về đặc điểm tập dữ liệu.

**Bước 2: Tiền xử lý dữ liệu (Preprocessing)**
* Mở và chạy file `02_preprocessing.ipynb`.
* **Lưu ý:** Bước này **bắt buộc** phải chạy trước bước 3.
* **Kết quả:** Script sẽ sinh ra 2 file `train_data.csv` và `test_data.csv` trong thư mục `data/processed/` (đã được chuẩn hóa và mã hóa).

**Bước 3: Huấn luyện & Đánh giá (Modeling)**
* Mở và chạy file `03_model.ipynb`.
* **Mục đích:**
    * Khởi tạo các class `LogisticRegression` và `KNN` tự viết.
    * Load dữ liệu từ bước 2.
    * Huấn luyện mô hình và so sánh kết quả với Scikit-learn.

---

## 6. Results
Dưới đây là bảng tổng hợp hiệu năng mô hình trên tập Test set (được trích xuất từ `03_model.ipynb`):

### Bảng so sánh độ chính xác (Metrics Comparison)

| Model | Implementation | Accuracy | Precision | Recall | F1-Score | Time (s) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression** | **NumPy (From Scratch)** | **91.86%** | **0.7948** | **0.6594** | **0.7208** | **~3.78s** |
| Logistic Regression | Scikit-learn | 92.05% | 0.8000 | 0.6687 | 0.7285 | ~0.02s |
| **KNN (K=5)** | **NumPy (From Scratch)** | **91.91%** | **0.8299** | **0.6192** | **0.7092** | **~5.30s** |
| KNN (K=5) | Scikit-learn | 91.91% | 0.8299 | 0.6192 | 0.7092 | ~0.06s |

### Phân tích & Trực quan hóa
1.  **Độ chính xác (Accuracy):**
    * Cả hai thuật toán tự cài đặt đều đạt độ chính xác xấp xỉ **92%**, chênh lệch không đáng kể (< 0.2%) so với thư viện Scikit-learn. Điều này chứng minh thuật toán và công thức toán học đã được cài đặt chính xác.
2.  **Thời gian thực thi (Runtime):**
    * **Scikit-learn** nhanh hơn vượt trội do được tối ưu hóa bằng C/Cython ở tầng thấp.
    * **NumPy Implementation** tuy chậm hơn (tính bằng giây) nhưng vẫn nhanh hơn nhiều so với việc dùng vòng lặp Python thuần túy nhờ áp dụng kỹ thuật **Vectorization**.
3.  **Recall (Quan trọng):**
    * Chỉ số Recall đạt mức ~62-66%. Điều này cho thấy mô hình phát hiện được khoảng 2/3 số lượng khách hàng thực sự rời bỏ. Đây là chỉ số cần ưu tiên cải thiện trong tương lai để tránh bỏ sót khách hàng rủi ro.

---

## 7. Project Structure
Cấu trúc thư mục của dự án được tổ chức như sau:


├── data/
│   ├── raw/                         # Chứa dữ liệu gốc (BankChurners.csv)
│   └── processed/                   # Chứa train_data.csv và test_data.csv (output của 02_preprocessing.ipynb)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb    # Phân tích dữ liệu khám phá (EDA) & trực quan hóa
│   ├── 02_preprocessing.ipynb       # Pipeline tiền xử lý dữ liệu (NumPy implementation)
│   └── 03_model.ipynb               # Cài đặt Logistic Regression & KNN thủ công
│
├── source/
│   └── visualization.py             # Module hỗ trợ trực quan hóa dùng trong 01_data_exploration.ipynb
│
├── README.md                        # Tài liệu hướng dẫn dự án
└── requirements.txt                 # Danh sách thư viện cần thiết

---

## 8. Challenges & Solutions

### 1. Hiệu năng tính toán
**Vấn đề:** KNN chạy chậm khi dùng vòng lặp lồng nhau.  
**Giải pháp:** Dùng **vectorization + broadcasting** để tính khoảng cách toàn bộ cùng lúc, cải thiện tốc độ đáng kể.

### 2. Chưa quen với thuật toán
**Vấn đề:** Khó triển khai KNN và Logistic Regression từ đầu do chưa nắm rõ cơ chế hoạt động.  
**Giải pháp:** Sử dụng AI hỗ trợ để tham khảo gợi ý, kiểm tra và điều chỉnh từng bước nhằm hiểu thuật toán dần.

---

## 9. Future Improvements
Để phát triển dự án này tốt hơn trong tương lai (vượt ra khuôn khổ bài tập):

1.  **Xử lý dữ liệu mất cân bằng (Imbalanced Data):**
    * Hiện tại tỷ lệ Churn chỉ chiếm ~16%, dẫn đến chỉ số Recall chưa cao (~62%). Cần áp dụng kỹ thuật để sinh thêm dữ liệu cho lớp Churn.
2.  **Tối ưu tham số (Hyperparameter Tuning):**
    * Cài đặt thuật toán Grid Search thủ công để tìm ra `Learning Rate` tốt nhất cho Logistic Regression và số `K` tối ưu cho KNN (thay vì chọn cố định K=5).
3.  **Mở rộng thuật toán:**
    * Thử nghiệm cài đặt thêm **Decision Tree** hoặc **Random Forest** để so sánh, vì các mô hình cây thường xử lý tốt hơn với dữ liệu phân loại hỗn hợp.

---

## 10. Acknowledgements
Dự án sử dụng dữ liệu từ Kaggle:

- **Tác giả**: Sakshi Goyal
- **Tên bộ dữ liệu**: Credit Card Customers
- **Nguồn (Source)**: [Kaggle Repository](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)
- **License: CC0**: Public Domain (Sử dụng công cộng)