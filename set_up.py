import os

def init_at_root():
    # 1. Danh sách các thư mục cần thiết
    folders = [
        "data/raw",
        "data/processed",
        "notebooks",
        "src",
        "results/models",
        "results/figures",
        "reports"
    ]
    
    # 2. Nội dung các file khởi tạo
    files = {
        "requirements.txt": "pandas\nnumpy\nmatplotlib\nseaborn\nscikit-learn\nxgboost",
        ".gitignore": (
            "__pycache__/\n"
            ".ipynb_checkpoints/\n"
            "data/raw/*\n"
            "!data/raw/.gitkeep\n"
            "results/models/*.pkl\n"
            "*.log"
        ),
        "src/data_loader.py": (
            "import pandas as pd\n\n"
            "def load_data(file_path):\n"
            "    \"\"\"Hàm load dữ liệu giao dịch Amazon\"\"\"\n"
            "    return pd.read_csv(file_path)"
        ),
        "src/visualization.py": (
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n\n"
            "def plot_confusion_matrix(cm, labels):\n"
            "    \"\"\"Hàm vẽ ma trận nhầm lẫn cho báo cáo\"\"\"\n"
            "    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels)\n"
            "    plt.show()"
        ),
        "README.md": (
            "# Amazon Order Risk Analysis\n\n"
            "## 🎯 Mục tiêu\n"
            "Dự báo rủi ro hủy đơn/hoàn hàng để tối ưu hóa chi phí vận hành.\n\n"
            "## 🛠 Thuật toán sử dụng\n"
            "- **Baseline:** Decision Tree (Kỹ thuật môn học)\n"
            "- **Advanced:** XGBoost (Công nghệ mới)\n"
        )
    }

    print("🚀 Đang khởi tạo cấu trúc dự án tại thư mục hiện tại...\n")

    # Tạo thư mục
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        # Tạo .gitkeep để folder không bị Git bỏ qua nếu rỗng
        with open(os.path.join(folder, ".gitkeep"), "w") as f:
            pass
        print(f"[✔] Created folder: {folder}")

    # Tạo file
    for file_path, content in files.items():
        # Đảm bảo thư mục cha của file tồn tại
        os.makedirs(os.path.dirname(file_path), exist_ok=True) if os.path.dirname(file_path) else None
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[✔] Created file:   {file_path}")

    print("\n✨ Xong! Cấu trúc đã sẵn sàng. Chúc nhóm làm BTL thuận lợi!")

if __name__ == "__main__":
    init_at_root()