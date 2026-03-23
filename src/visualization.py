import matplotlib.pyplot as plt
import seaborn as sns

def plot_confusion_matrix(cm, labels):
    """Hàm vẽ ma trận nhầm lẫn cho báo cáo"""
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels)
    plt.show()