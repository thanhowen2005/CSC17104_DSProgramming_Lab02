import numpy as np
import matplotlib.pyplot as plt
import math

def plot_all_numeric(data, bins=20):
    """
    Vẽ histogram cho tất cả các cột numeric.
    Hiển thị 2 cột subplot mặc định.
    """
    numeric_cols = [c for c in data.dtype.names if np.issubdtype(data[c].dtype, np.number)]
    
    import math
    rows = math.ceil(len(numeric_cols)/2)
    fig, axes = plt.subplots(rows, 2, figsize=(12, rows*4))
    axes = axes.flatten()
    
    for i, col in enumerate(numeric_cols):
        clean = data[col][~np.isnan(data[col])]
        axes[i].hist(clean, bins=bins)
        axes[i].set_title(f"Histogram of {col}")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Count")
    
    # ẩn ô thừa nếu số cột lẻ
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.show()


def plot_all_categorical(data):
    """
    Vẽ bar chart cho tất cả các cột categorical.
    Hiển thị 2 cột subplot mặc định.
    """
    categorical_cols = [c for c in data.dtype.names if not np.issubdtype(data[c].dtype, np.number)]
    
    import math
    rows = math.ceil(len(categorical_cols)/2)
    fig, axes = plt.subplots(rows, 2, figsize=(12, rows*4))
    axes = axes.flatten()
    
    for i, col in enumerate(categorical_cols):
        vals, counts = np.unique(data[col].astype(str), return_counts=True)
        axes[i].bar(vals, counts)
        axes[i].set_title(f"Bar Chart of {col}")
        axes[i].tick_params(axis='x', rotation=45)
    
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.show()


def plot_scatter(data, col_x, col_y):
    x = data[col_x]
    y = data[col_y]
    
    x_clean = x[~np.isnan(x)] if np.issubdtype(x.dtype, np.number) else x
    y_clean = y[~np.isnan(y)] if np.issubdtype(y.dtype, np.number) else y
    
    plt.scatter(x_clean, y_clean)
    plt.xlabel(col_x)
    plt.ylabel(col_y)
    plt.title(f"Scatter Plot: {col_x} vs {col_y}")
    plt.show()


def eda_numeric_categorical_vs_target(data, target_col, target_map):
    """
    EDA tự động:
    - Numeric features: tính correlation với target nhị phân
    - Categorical features: vẽ bar chart phân phối theo target
    data        : numpy structured array
    target_col  : tên cột target (categorical nhị phân)
    target_map  : dict mapping target value → 0/1
    """
    # -----------------------------
    # Target numeric
    # -----------------------------
    target_numeric = np.array([target_map[x] for x in data[target_col]])

    # -----------------------------
    # Phân loại numeric / categorical
    # -----------------------------
    numeric_cols = [c for c in data.dtype.names if np.issubdtype(data[c].dtype, np.number)]
    categorical_cols = [c for c in data.dtype.names if c not in numeric_cols and c != target_col]

    # -----------------------------
    # Numeric features: correlation
    # -----------------------------
    print("=== Numeric Features Correlation ===")
    corr_with_target = []
    for col in numeric_cols:
        x = data[col][~np.isnan(data[col])]
        y = target_numeric[~np.isnan(data[col])]
        min_len = min(len(x), len(y))
        corr = np.corrcoef(x[:min_len], y[:min_len])[0,1]
        corr_with_target.append(corr)
        print(f"{col:25} : {corr:.3f}")


    # Vẽ bar chart numeric
    plt.figure(figsize=(12,5))
    
    # Truyền list 'colors' vào tham số color
    colors = ['blue' if x >= 0 else 'orange' for x in corr_with_target]
    plt.bar(numeric_cols, corr_with_target, color=colors) 
    
    # Thêm đường kẻ ngang ở số 0 cho dễ nhìn (tùy chọn)
    plt.axhline(0, color='black', linewidth=0.8) 

    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Correlation with target")
    plt.title(f"Correlation of numeric features with {target_col}")
    plt.tight_layout()
    plt.show()
    # -----------------------------
    # Categorical features: bar chart theo target
    # -----------------------------
    print("\n=== Categorical Features Distribution by Target ===")
    for col in categorical_cols:
        categories = np.unique(data[col].astype(str))
        counts_0, counts_1 = [], []
        for cat in categories:
            mask = data[col].astype(str) == cat
            counts_0.append(np.sum(target_numeric[mask]==0))
            counts_1.append(np.sum(target_numeric[mask]==1))
        # Vẽ stacked bar chart
        plt.figure(figsize=(max(6, len(categories)),4))
        plt.bar(categories, counts_0, label='Target=0')
        plt.bar(categories, counts_1, bottom=counts_0, label='Target=1')
        plt.xticks(rotation=45, ha='right')
        plt.ylabel("Count")
        plt.title(f"{col} distribution by {target_col}")
        plt.legend()
        plt.tight_layout()
        plt.show()



def show_boxplots(data):
    """
    Hàm hiển thị thống kê và vẽ Boxplot (dạng lưới 2 cột).
    Có tính và hiển thị số lượng Outliers.
    """
    print("=== Thống kê & Biểu đồ ===")

    # Lọc lấy các cột số
    numeric_cols = []
    for c in data.dtype.names:
        col = data[c]
        if np.issubdtype(col.dtype, np.number):
            clean = col[~np.isnan(col)] # Bỏ NaN
            if clean.size > 0:
                numeric_cols.append((c, clean))
    
    num_plots = len(numeric_cols)
    if num_plots == 0:
        print("Không có cột dữ liệu số!")
        return

    # Tính số dòng cần thiết (cho 2 cột)
    n_cols = 4
    n_rows = math.ceil(num_plots / n_cols)
    
    # Tạo khung hình
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
    axes = axes.flatten() # Trải phẳng để dễ gọi vòng lặp

    # Vẽ từng biểu đồ
    for i, (name, col_data) in enumerate(numeric_cols):
        # --- 1. TÍNH TOÁN OUTLIERS ---
        Q1 = np.percentile(col_data, 25)
        Q3 = np.percentile(col_data, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Đếm số điểm nằm ngoài khoảng này
        outliers = col_data[(col_data < lower_bound) | (col_data > upper_bound)]
        num_outliers = outliers.size
        percent_outliers = (num_outliers / col_data.size) * 100

        # In ra màn hình console (nếu muốn xem chi tiết)
        print(f"> {name + ":":<25} {num_outliers:>3} outliers ({percent_outliers:.2f}%)")

        # --- 2. VẼ BIỂU ĐỒ ---
        axes[i].boxplot(col_data, vert=True, patch_artist=True,
                        boxprops=dict(facecolor='lightblue'),
                        flierprops=dict(marker='o', color='red', markersize=5)) # Tô màu đỏ cho outlier
        
        # Hiển thị số lượng outliers ngay trên tiêu đề
        axes[i].set_title(f"{name}\n(Outliers: {num_outliers})")
        axes[i].grid(True, linestyle='--', alpha=0.5)

    # Xóa các ô thừa (nếu tổng số biểu đồ là lẻ)
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()