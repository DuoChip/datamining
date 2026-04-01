# %%
import pandas as pd
import numpy as np
import datetime as dt
import os
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import re

# %%
# 1. Load và Khám phá Dữ liệu Thô

print("1. Đang tải và làm sạch dữ liệu (Data Cleaning)...")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'data.csv')

# Load dữ liệu trực tiếp từ file data.csv
df = pd.read_csv(RAW_DATA_PATH, encoding='ISO-8859-1')

df_raw = df_raw = df.copy()


print(f"Kích thước dữ liệu gốc: {df.shape}")
print("Các cột hiện có:", df.columns.tolist())
df.head()

# %%
# --- BƯỚC 1: XỬ LÝ KÝ TỰ RÁC VÀ MISSING IDs ---
# Chuyển đổi toàn bộ chữ 'ERROR' (hoặc biến thể) thành NaN
df.replace(['ERROR', 'Error', 'error'], np.nan, inplace=True)

# Xóa các dòng không có CustomerID hoặc OrderID (không định danh được)
df_clean = df.dropna(subset=['CustomerID', 'OrderID']).copy()

# --- BƯỚC 2: CHUẨN HÓA NGÀY THÁNG ---
# Ép kiểu OrderDate, những giá trị sai định dạng sẽ biến thành NaT (Not a Time)
df_clean['OrderDate'] = pd.to_datetime(df_clean['OrderDate'], errors='coerce')
df_clean.dropna(subset=['OrderDate'], inplace=True) # Bỏ những dòng NaT

# --- BƯỚC 3: XỬ LÝ TRẠNG THÁI & SỐ LƯỢNG (QUANTITY) ---
# Loại bỏ các đơn hàng bị hủy hoặc hoàn trả (nếu bài toán chỉ tính doanh thu thực tế)
df_clean = df_clean[~df_clean['OrderStatus'].isin(['Cancelled', 'Returned', 'Pending'])]

# Ép kiểu Quantity sang số, ép các lỗi thành NaN, xóa bỏ NaN
df_clean['Quantity'] = pd.to_numeric(df_clean['Quantity'], errors='coerce')
df_clean.dropna(subset=['Quantity'], inplace=True)

# Lọc bỏ số lượng <= 0, sau đó làm tròn và ép về số nguyên
df_clean = df_clean[df_clean['Quantity'] > 0]
df_clean['Quantity'] = df_clean['Quantity'].round().astype(int)

# --- BƯỚC 4: XỬ LÝ TIỀN TỆ & TÍNH TOÁN DOANH THU ---
# Điền 0 cho các chi phí/chiết khấu bị trống
for col in ['UnitPrice', 'Discount', 'Tax', 'ShippingCost']:
    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0)


# %%
print("\n--- THỐNG KÊ MÔ TẢ TỔNG QUAN ---")
# 1. Kiểm tra kiểu dữ liệu và số lượng non-null
print(df_clean.info())

# 2. Thống kê các cột số (Min, Max, Mean, Phân vị...)
print("\n[Thống kê biến định lượng]:")
print(df_clean.describe().round(2))

# 3. Thống kê các cột phân loại/chuỗi (Số giá trị duy nhất, giá trị xuất hiện nhiều nhất...)
print("\n[Thống kê biến phân loại]:")
print(df_clean.describe(include=['object', 'category']))

# %%
print("\n--- ĐANG VẼ BIỂU ĐỒ THỐNG KÊ MÔ TẢ ---")

# Cài đặt phong cách (style) cho biểu đồ
sns.set_theme(style="whitegrid")

# Tạo một khung chứa 4 biểu đồ (2 hàng, 2 cột)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Báo Cáo Thống Kê Mô Tả Dữ Liệu', fontsize=18, fontweight='bold', y=1.02)

# ==========================================
# BIỂU ĐỒ 1: Phân phối doanh thu (Histogram)
# Giúp xem khách hàng thường chi tiêu ở mức giá nào nhất
# ==========================================
sns.histplot(df_clean['TotalAmount'], bins=30, kde=True, color='skyblue', ax=axes[0, 0])
axes[0, 0].set_title('Phân phối Doanh thu (Total Amount)', fontsize=14)
axes[0, 0].set_xlabel('Total Amount ($)')
axes[0, 0].set_ylabel('Số lượng đơn hàng')

# ==========================================
# BIỂU ĐỒ 2: Boxplot của Số lượng (Quantity)
# Giúp trực quan hóa hiệu quả của bước xử lý Outliers trước đó
# ==========================================
sns.boxplot(x=df_clean['Quantity'], color='lightgreen', ax=axes[0, 1])
axes[0, 1].set_title('Mức độ phân tán Số lượng mua (Quantity Boxplot)', fontsize=14)
axes[0, 1].set_xlabel('Quantity')

# ==========================================
# BIỂU ĐỒ 3: Top 10 Danh mục sản phẩm bán chạy nhất (Bar chart)
# Phân tích biến phân loại (Categorical variable)
# ==========================================
# Lọc bỏ giá trị 'Unknown' nếu muốn biểu đồ tập trung vào dữ liệu thật
top_categories = df_clean[df_clean['Category'] != 'Unknown']['Category'].value_counts().head(10)

sns.barplot(x=top_categories.values, y=top_categories.index, palette='viridis', ax=axes[1, 0])
axes[1, 0].set_title('Top 10 Danh mục sản phẩm (Categories)', fontsize=14)
axes[1, 0].set_xlabel('Số lượng giao dịch')
axes[1, 0].set_ylabel('Danh mục')

# ==========================================
# BIỂU ĐỒ 4: Ma trận tương quan (Correlation Heatmap)
# Xem mối liên hệ giữa Số lượng, Đơn giá, Chiết khấu và Tổng tiền
# ==========================================
numeric_cols_for_corr = ['Quantity', 'UnitPrice', 'Discount', 'Tax', 'ShippingCost', 'TotalAmount']
corr_matrix = df_clean[numeric_cols_for_corr].corr()

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5, ax=axes[1, 1])
axes[1, 1].set_title('Ma trận tương quan các biến số (Correlation Matrix)', fontsize=14)

# ==========================================
# HIỂN THỊ BIỂU ĐỒ
# ==========================================
plt.tight_layout() # Căn chỉnh tự động để chữ không bị đè lên nhau
plt.show()

# %%
print("\n--- KIỂM ĐỊNH PHÂN PHỐI CHUẨN & PHÂN TÍCH TỔNG HỢP ---")

# Các biến định lượng cần kiểm định
numeric_cols = ['Quantity', 'UnitPrice', 'TotalAmount']

# Tạo một list để lưu kết quả tổng hợp
normality_results = []

for col in numeric_cols:
    # Bỏ qua các giá trị NaN (nếu còn sót) để thuật toán chạy không bị lỗi
    data = df_clean[col].dropna()
    
    # 1. Tính toán Skewness (Độ lệch) và Kurtosis (Độ nhọn)
    skewness = data.skew()
    kurtosis = data.kurtosis()
    
    # 2. Kiểm định phân phối chuẩn bằng D'Agostino's K-squared test 
    # (Phù hợp cho tập dữ liệu lớn > 5000 dòng hơn là Shapiro-Wilk)
    stat, p_value = stats.normaltest(data)
    
    # 3. Kết luận dựa trên p-value (Mức ý nghĩa alpha = 0.05)
    is_normal = "Có" if p_value > 0.05 else "Không"
    
    # Lưu vào danh sách
    normality_results.append({
        'Biến số': col,
        'Mean': round(data.mean(), 2),
        'Median': round(data.median(), 2),
        'Skewness': round(skewness, 2),
        'Kurtosis': round(kurtosis, 2),
        'P-Value': p_value,
        'Phân phối chuẩn?': is_normal
    })

# Tạo DataFrame tổng hợp và in ra màn hình
df_summary = pd.DataFrame(normality_results)
print("\n[BẢNG TỔNG HỢP KIỂM ĐỊNH DỮ LIỆU ĐỊNH LƯỢNG]")
print(df_summary.to_string(index=False))

# %%
# Vẽ biểu đồ Q-Q Plot cho 3 biến
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Kiểm tra Phân phối chuẩn bằng Q-Q Plot', fontsize=16, fontweight='bold', y=1.05)

for i, col in enumerate(numeric_cols):
    data = df_clean[col].dropna()
    # stats.probplot sẽ vẽ các điểm phân vị của dữ liệu so với phân phối chuẩn lý thuyết
    stats.probplot(data, dist="norm", plot=axes[i])
    axes[i].set_title(f'Q-Q Plot: {col}')
    axes[i].set_xlabel('Phân vị lý thuyết (Theoretical Quantiles)')
    axes[i].set_ylabel('Giá trị thực tế (Ordered Values)')

plt.tight_layout()
plt.show()

# %%
print("\n--- XỬ LÝ MISSING VALUES BẰNG LOGIC MAPPING ---")

# 1. Điền Category và Brand dựa trên ProductID
# Tạo từ điển (dictionary) ánh xạ từ ProductID sang Category/Brand từ những dòng có dữ liệu
category_map = df_clean.dropna(subset=['Category']).set_index('ProductID')['Category'].to_dict()
brand_map = df_clean.dropna(subset=['Brand']).set_index('ProductID')['Brand'].to_dict()

# Áp dụng map để điền phần thiếu
df_clean['Category'] = df_clean['Category'].fillna(df_clean['ProductID'].map(category_map))
df_clean['Brand'] = df_clean['Brand'].fillna(df_clean['ProductID'].map(brand_map))



# %%
# Điền 'Unknown' cho các cột Text/ID còn sót lại
remaining_cols = ['CustomerName', 'ProductName', 'ProductID', 'OrderStatus', 'SellerID', 'PaymentMethod', 'City', 'State', 'Country']

for col in remaining_cols:
    # Kiểm tra xem cột có tồn tại trong DataFrame không để tránh lỗi
    if col in df_clean.columns:
        df_clean[col] = df_clean[col].fillna('Unknown')


# Kiểm tra lại lần cuối xem còn cột nào chứa NaN không
print("\n[Kiểm tra tổng quát] Số lượng NaN hiện tại của mỗi cột:")
print(df_clean.isna().sum())

# %%
print("\n--- XỬ LÝ OUTLIERS BẰNG IQR CAPPING ---")

numeric_cols_to_cap = ['Quantity', 'UnitPrice', 'TotalAmount']

# Tạo khung vẽ biểu đồ: số hàng = số lượng biến cần xử lý, 2 cột (Trước và Sau)
fig, axes = plt.subplots(nrows=len(numeric_cols_to_cap), ncols=2, figsize=(14, 4 * len(numeric_cols_to_cap)))
fig.suptitle('So sánh phân tán dữ liệu Trước và Sau khi xử lý Outliers', fontsize=16, fontweight='bold', y=1.02)

for i, col in enumerate(numeric_cols_to_cap):
    # ==========================================
    # 1. VẼ BIỂU ĐỒ TRƯỚC KHI XỬ LÝ (BEFORE)
    # ==========================================
    sns.boxplot(x=df_clean[col], color='lightcoral', ax=axes[i, 0])
    axes[i, 0].set_title(f'[Before] Phân tán của {col}', fontsize=12)
    
    # ==========================================
    # 2. THỰC HIỆN CAPPING (Tính toán IQR)
    # ==========================================
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Áp dụng Capping (ghi đè trực tiếp lên cột)
    df_clean[col] = np.where(df_clean[col] > upper_bound, upper_bound,
                    np.where(df_clean[col] < lower_bound, lower_bound, df_clean[col]))
    
    # ==========================================
    # 3. VẼ BIỂU ĐỒ SAU KHI XỬ LÝ (AFTER)
    # ==========================================
    sns.boxplot(x=df_clean[col], color='lightgreen', ax=axes[i, 1])
    axes[i, 1].set_title(f'[After] Phân tán của {col} (Đã Capping)', fontsize=12)

# Căn chỉnh và hiển thị biểu đồ
plt.tight_layout()
plt.show()

# %%

print("\n--- XỬ LÝ NHIỄU (NOISE) ---")

# 1. Nhóm 1: Các cột dùng Title Case (Viết hoa chữ cái đầu)
title_cols = ['CustomerName', 'ProductName', 'Brand', 'Category', 'City']
for col in title_cols:
    # str.replace(r'\s+', ' ', regex=True): Gom nhiều khoảng trắng ở giữa thành 1 khoảng trắng duy nhất
    df_clean[col] = df_clean[col].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip().str.title()

# 2. Nhóm 2: Các cột dùng UPPERCASE (Viết hoa toàn bộ chữ cái)
# Bổ sung xử lý luôn cho các cột ID và State để format đồng nhất tuyệt đối
upper_cols = ['State', 'PaymentMethod', 'CustomerID', 'OrderID', 'ProductID', 'SellerID']
for col in upper_cols:
    if col in df_clean.columns:
        df_clean[col] = df_clean[col].astype(str).str.strip().str.upper()

# 3. Xử lý logic số (Giá trị âm)
df_clean['UnitPrice'] = df_clean['UnitPrice'].abs()
df_clean['TotalAmount'] = df_clean['TotalAmount'].abs()


# %%

# Tính toán lại TotalAmount nếu bị trống
calculated_total = (df_clean['Quantity'] * df_clean['UnitPrice']) * (1 - df_clean['Discount']) + df_clean['Tax'] + df_clean['ShippingCost']

df_clean['TotalAmount'] = pd.to_numeric(df_clean['TotalAmount'], errors='coerce')
df_clean['TotalAmount'] = df_clean['TotalAmount'].fillna(calculated_total)

# %%
print(f"Dữ liệu sau khi làm sạch: {df_clean.shape}")
df_clean.head()

# %%

print("\n=======================================================")
print(" BÁO CÁO TỔNG KẾT: SO SÁNH TRƯỚC VÀ SAU TIỀN XỬ LÝ")
print("=======================================================\n")

# 1. THỐNG KÊ CÁC THÔNG SỐ SO SÁNH (STATISTICS)
# Tạo bảng so sánh
comparison_stats = pd.DataFrame({
    'Chỉ số': [
        'Tổng số dòng (Rows)', 
        'Tổng số giá trị khuyết (NaN)', 
        'Số lượng (Quantity) - Trung bình', 
        'Số lượng (Quantity) - Lớn nhất (Max)', 
        'Tổng tiền (TotalAmount) - Lớn nhất (Max)'
    ],
    'Dữ liệu thô (Raw)': [
        len(df_raw),
        df_raw.isna().sum().sum(),
        round(pd.to_numeric(df_raw['Quantity'], errors='coerce').mean(), 2),
        round(pd.to_numeric(df_raw['Quantity'], errors='coerce').max(), 2),
        round(pd.to_numeric(df_raw['TotalAmount'], errors='coerce').max(), 2)
    ],
    'Đã làm sạch (Cleaned)': [
        len(df_clean),
        df_clean.isna().sum().sum(),
        round(df_clean['Quantity'].mean(), 2),
        round(df_clean['Quantity'].max(), 2),
        round(df_clean['TotalAmount'].max(), 2)
    ]
})

print(comparison_stats.to_string(index=False))


# 2. VẼ DASHBOARD BIỂU ĐỒ SO SÁNH TRỰC QUAN
print("\n-> Đang tạo biểu đồ so sánh...")
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('So sánh Dữ liệu Thô (Raw) vs Đã làm sạch (Cleaned)', fontsize=18, fontweight='bold', y=1.02)

# ----- BIỂU ĐỒ 1: So sánh tổng số giá trị Khuyết (NaN) -----
nan_counts = [df_raw.isna().sum().sum(), df_clean.isna().sum().sum()]
axes[0, 0].bar(['Raw Data', 'Cleaned Data'], nan_counts, color=['lightcoral', 'lightgreen'])
axes[0, 0].set_title('Tổng số giá trị khuyết (Missing Values)', fontsize=14)
axes[0, 0].set_ylabel('Số lượng ô bị trống')
# Thêm text hiển thị số lượng trên cột
for i, v in enumerate(nan_counts):
    axes[0, 0].text(i, v + (max(nan_counts)*0.02), str(v), ha='center', fontweight='bold', fontsize=12)

# ----- BIỂU ĐỒ 2: So sánh độ nhiễu của Category (Số lượng danh mục duy nhất) -----
# Dữ liệu raw có thể chứa ' ERROR', 'Clothing', 'clothing ', 'Clothing' -> Tính là 4
# Dữ liệu clean đã gộp lại chuẩn xác
cat_unique = [df_raw['Category'].nunique(dropna=False), df_clean['Category'].nunique()]
axes[0, 1].bar(['Raw Data', 'Cleaned Data'], cat_unique, color=['orange', 'teal'])
axes[0, 1].set_title('Số lượng Phân loại Danh mục (Unique Categories)\n(Giảm xuống nhờ chuẩn hóa Text Noise)', fontsize=14)
axes[0, 1].set_ylabel('Số lượng Category')
for i, v in enumerate(cat_unique):
    axes[0, 1].text(i, v + (max(cat_unique)*0.02), str(v), ha='center', fontweight='bold', fontsize=12)

# ----- BIỂU ĐỒ 3: Boxplot so sánh Outlier của Quantity -----
# Chuẩn bị dữ liệu để gộp chung biểu đồ
raw_qty = pd.to_numeric(df_raw['Quantity'], errors='coerce').dropna()
clean_qty = df_clean['Quantity']

df_plot_qty = pd.DataFrame({
    'Trạng thái': ['Raw Data'] * len(raw_qty) + ['Cleaned Data'] * len(clean_qty),
    'Quantity': pd.concat([raw_qty, clean_qty], ignore_index=True)
})
sns.boxplot(x='Trạng thái', y='Quantity', data=df_plot_qty, palette=['lightcoral', 'lightgreen'], ax=axes[1, 0])
axes[1, 0].set_title('Phân tán Số lượng mua (Loại bỏ giá trị âm & Capping)', fontsize=14)

# ----- BIỂU ĐỒ 4: Boxplot so sánh Outlier của Total Amount -----
raw_amt = pd.to_numeric(df_raw['TotalAmount'], errors='coerce').dropna()
clean_amt = df_clean['TotalAmount']

df_plot_amt = pd.DataFrame({
    'Trạng thái': ['Raw Data'] * len(raw_amt) + ['Cleaned Data'] * len(clean_amt),
    'Total Amount': pd.concat([raw_amt, clean_amt], ignore_index=True)
})
sns.boxplot(x='Trạng thái', y='Total Amount', data=df_plot_amt, palette=['lightcoral', 'lightgreen'], ax=axes[1, 1])
axes[1, 1].set_title('Phân tán Tổng tiền (Loại bỏ giá trị ngoại lệ vô lý)', fontsize=14)

plt.tight_layout()
plt.show()

print("\nHOÀN TẤT QUÁ TRÌNH TIỀN XỬ LÝ!")

# %%
# ==========================================
# BULLET 2 & 3 (CV): RFM ANALYSIS
# ==========================================
print("\n2. Đang phân tích RFM và LTV...")

# Lấy ngày hiện tại làm mốc (Snapshot date)
snapshot_date = df_clean['OrderDate'].max() + dt.timedelta(days=1)

rfm = df_clean.groupby('CustomerID').agg({
    'OrderDate': lambda x: (snapshot_date - x.max()).days, # Recency
    'OrderID': 'nunique',                                  # Frequency
    'TotalAmount': 'sum'                                   # Monetary (Sales)
}).reset_index()

# Tính RFM cho từng khách hàng
rfm.rename(columns={
    'OrderDate': 'Recency',
    'OrderID': 'Frequency',
    'TotalAmount': 'Monetary'
}, inplace=True)

# %%
# Tính Customer LTV (Historical Lifetime Value) và AOV (Average Order Value)
rfm['Customer_LTV'] = rfm['Monetary']
rfm['Average_Order_Value'] = rfm['Monetary'] / rfm['Frequency']

print("3. Tính toán Churn Rate & Customer Segmentation (Top 20%)...")

# Định nghĩa Churn (Khách hàng rời bỏ): Không mua hàng trong 6 tháng (180 ngày) qua
rfm['Is_Churned'] = np.where(rfm['Recency'] > 180, 1, 0)

# Phân khúc khách hàng: Tìm Top 20% High-Value Clients dựa trên Customer LTV (Monetary)
# Lấy mốc bách phân vị thứ 80 (80th percentile)
top_20_threshold = rfm['Customer_LTV'].quantile(0.80)

# Gắn nhãn phân khúc
rfm['Segment'] = np.where(
    rfm['Customer_LTV'] >= top_20_threshold, 
    'Top 20% High-Value', 
    'Standard Client'
)

# %%
print(f"Dữ liệu sau khi gán nhãn: {rfm.shape}")
rfm.head()

# %%

# ==========================================
# XUẤT DỮ LIỆU CHO TABLEAU DASHBOARD
# ==========================================
print("\n4. Đang xuất file dữ liệu cho Tableau...")

# Bảng 1: Bảng tổng hợp RFM & Segmentation (Dùng để vẽ biểu đồ khách hàng)
PROCESSED_RFM_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'tableau_rfm_segmentation.csv')
os.makedirs(os.path.dirname(PROCESSED_RFM_PATH), exist_ok=True)
rfm.to_csv(PROCESSED_RFM_PATH, index=False)

# Bảng 2: Bảng chi tiết giao dịch đã làm sạch (Dùng để vẽ Time-series Sales trên Tableau)
# Gắn thêm nhãn Segment vào từng dòng giao dịch để Tableau dễ filter
df_final = df_clean.merge(rfm[['CustomerID', 'Segment', 'Is_Churned']], on='CustomerID', how='left')
PROCESSED_TRANSACTIONS_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'tableau_transactions_clean.csv')
df_final.to_csv(PROCESSED_TRANSACTIONS_PATH, index=False)

print(f"-> Đã xuất file tổng hợp khách hàng: {PROCESSED_RFM_PATH}")
print(f"-> Đã xuất file chi tiết giao dịch: {PROCESSED_TRANSACTIONS_PATH}")
print("\nHOÀN TẤT! Bạn có thể import 2 file CSV này vào Tableau để xây dựng Dashboard.")


