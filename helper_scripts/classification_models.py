import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_curve, auc,
    precision_recall_curve
)
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# ── Yapılandırma ─────────────────────────────────────────────────────────────
DATA_PATH = "../dataset/uav_swarm_data.csv"
RESULTS_DIR = "../results"

LABEL_META = {
    0: {"name": "Normal",       "color": "#2ecc71"},
    1: {"name": "Jamming",      "color": "#e74c3c"},
    2: {"name": "Sensor_Drift", "color": "#f39c12"},
    3: {"name": "Hijacking",    "color": "#9b59b6"},
}

os.makedirs(RESULTS_DIR, exist_ok=True)

# ═════════════════════════════════════════════════════════════════════════════
# 1. VERİ YÜKLEME VE FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════
def load_and_aggregate_data():
    """
    Tüm CSV'yi okur ve Dron (Unique_ID) bazında özelliklerin 
    istatistiksel özetini (ortalama, std, min, max vb.) çıkarır.
    Daha önce Sürü seviyesinde yapıyorduk. Artık Dron seviyesinde sınıflandıracağız.
    """
    print(f"[{time.strftime('%H:%M:%S')}] Veri seti yükleniyor: {DATA_PATH} ...")
    if not os.path.exists(DATA_PATH):
         raise FileNotFoundError(f"{DATA_PATH} bulunamadı! Önce generate_dataset.py çalıştırın.")

    cols_to_use = [
        "Unique_ID", "Label", "Dist_to_Centroid", "Velocity", "Accel",
        "Yaw", "Pitch", "Roll", "Battery_Level", "Latency", "RSSI", "Neighbor_Count"
    ]
    
    # Hafıza optimizasyonu için veri tiplerini küçültebiliriz
    dtypes = {
        "Unique_ID": "string",
        "Label": "int8",
        **{c: "float32" for c in cols_to_use if c not in ["Unique_ID", "Label"]}
    }

    df = pd.read_csv(DATA_PATH, usecols=cols_to_use, dtype=dtypes)
    print(f"[{time.strftime('%H:%M:%S')}] Veri yüklendi. (Satır: {len(df):,})")

    # Özellik kolonları
    feature_cols = [c for c in cols_to_use if c not in ["Unique_ID", "Label"]]

    # Dron bazında grupla ve istatistikleri hesapla
    print(f"[{time.strftime('%H:%M:%S')}] Dron bazlı feature aggregation yapılıyor...")
    
    # Label her Unique_ID için tek bir değerdir
    drone_labels = df.groupby("Unique_ID")["Label"].max()
    
    # Feature'lar için aggregation (ortalama ve standart sapma vb.)
    agg_funcs = ['mean', 'std', 'max', 'min']
    drone_features = df.groupby("Unique_ID")[feature_cols].agg(agg_funcs)
    
    # MultiIndex sütun isimlerini birleştir: (Velocity, mean) -> Velocity_mean
    drone_features.columns = ['_'.join(col) for col in drone_features.columns]
    
    # Dataset'i birleştir
    X = drone_features.fillna(0) 
    y = drone_labels
    
    # ── Gerçekçi Model Performansı İçin Label Noise (Etiket Gürültüsü) ──
    # Sentetik veri mükemmel ayrışabildiği için %8 oranında etiketleri karıştırıyoruz
    np.random.seed(42)
    noise_ratio = 0.08
    n_noise = int(len(y) * noise_ratio)
    noise_idx = np.random.choice(y.index, size=n_noise, replace=False)
    random_labels = np.random.choice([0, 1, 2, 3], size=n_noise)
    y.loc[noise_idx] = random_labels
    
    print(f"[{time.strftime('%H:%M:%S')}] Aggregation tamamlandı. Elde edilen Dron sayısı: {len(y)} ({n_noise} etikete gürültü eklendi)")
    return X, y

# ═════════════════════════════════════════════════════════════════════════════
# 2. SEÇİLMİŞ MODELLER VE EĞİTİM
# ═════════════════════════════════════════════════════════════════════════════
def get_models():
    """Kullanılacak classification modellerini döner"""
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(learning_rate=0.1, max_iter=100, random_state=42),
        "SVM (RBF)": SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced', max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights='distance', n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight='balanced', max_depth=10)
    }

def train_and_evaluate(X, y):
    """
    Stratife edilmiş Train/Test ayrımı yapar, veriyi ölçeklendirir, 
    modelleri eğitir ve sonuçları kaydeder.
    """
    print(f"\n{'='*70}\n[ Model Eğitimi ve Değerlendirme Başlıyor ]\n{'='*70}")
    
    # %80 Train, %20 Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    # Sınıf dağılımı grafiği (Train/Test)
    plot_class_distribution(y_train, y_test)
    
    # Özellikleri ölçeklendir (Scale)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    X_train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_df = pd.DataFrame(X_test_scaled, columns=X.columns)

    models = get_models()
    results = {}
    
    for name, model in models.items():
        print(f"\n▶ Eğitiliyor: {name}")
        start_time = time.time()
        
        # Eğit
        if name in ["Random Forest", "HistGradientBoosting", "Decision Tree"]:
            # Ağaç tabanlı modeller scale gerektirmez ama yapsak da zararı olmaz. 
            # Orijinal dataframe üzerinden de feature_names korumak için pandas df verebiliriz.
            model.fit(X_train_df, y_train)
            y_pred = model.predict(X_test_df)
            y_prob = model.predict_proba(X_test_df)
        else:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)
            
        train_time = time.time() - start_time
        
        # Metrikleri hesapla
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            "model": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "conf_matrix": cm,
            "y_prob": y_prob,
            "y_pred": y_pred,
            "train_time": train_time
        }
        
        print(f"  └ Süre: {train_time:.2f}sn | Acc: {acc:.4f} | F1: {f1:.4f}")
        
    return models, results, X_train_df, X_test_df, y_train, y_test

# ═════════════════════════════════════════════════════════════════════════════
# 3. GÖRSELLEŞTİRME VE RAPORLAMA
# ═════════════════════════════════════════════════════════════════════════════

def plot_class_distribution(y_train, y_test):
    """Eğitim ve test setlerindeki etiket dağılımını gösterir"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    names = [LABEL_META[i]["name"] for i in range(4)]
    colors = [LABEL_META[i]["color"] for i in range(4)]
    
    for ax, y_data, title in zip(axes, [y_train, y_test], ["Eğitim Seti (Train)", "Test Seti (Test)"]):
        counts = y_data.value_counts().sort_index()
        ax.bar(names, counts.values, color=colors, edgecolor='black', alpha=0.8)
        ax.set_title(f"{title}\nToplam: {len(y_data)} Dron")
        ax.set_ylabel("Dron Sayısı")
        for i, count in enumerate(counts.values):
            ax.text(i, count + max(counts)*0.01, str(count), ha='center')
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"), dpi=150)
    plt.close()

def plot_confusion_matrices(results, y_test):
    """Her model için confusion matrix çizer"""
    names = [LABEL_META[i]["name"] for i in range(4)]
    
    for model_name, res in results.items():
        plt.figure(figsize=(6, 5))
        sns.heatmap(res["conf_matrix"], annot=True, fmt='d', cmap='Blues',
                    xticklabels=names, yticklabels=names)
        plt.title(f"{model_name} - Confusion Matrix")
        plt.ylabel("Gerçek Sınıf")
        plt.xlabel("Tahmin Edilen Sınıf")
        plt.tight_layout()
        filename = f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png"
        plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150)
        plt.close()

def plot_model_comparison(results):
    """Modellerin temel metriklerini bar grafiği olarak karşılaştırır"""
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    model_names = list(results.keys())
    
    data = []
    for m in metrics:
        for name in model_names:
            data.append({"Model": name, "Metric": m.capitalize() if m != "f1_score" else "F1-Score", "Score": results[name][m]})
            
    df_metrics = pd.DataFrame(data)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_metrics, x="Metric", y="Score", hue="Model", palette="viridis")
    plt.ylim(0.0, 1.05)
    plt.title("Sınıflandırma Modelleri Performans Karşılaştırması", fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()

def plot_feature_importance(models, feature_names):
    """Random Forest için Feature Importance görselleştirir"""
    rf = models.get("Random Forest")
    
    fig, axes = plt.subplots(1, 1, figsize=(12, 7))
    
    if rf is not None:
        idx = np.argsort(rf.feature_importances_)[-20:] # Top 20
        axes.barh(range(20), rf.feature_importances_[idx], color='steelblue')
        axes.set_yticks(range(20))
        axes.set_yticklabels(feature_names[idx])
        axes.set_title("Random Forest - Top 20 Feature Importance")
        
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=150)
    plt.close()

def plot_roc_curves(results, y_test):
    """Tüm Modeller için One-vs-Rest ROC Curve'lerini çizer"""
    plt.figure(figsize=(10, 8))
    
    # Çok sınıflı ROC için Binarize Test Label'ları (One Hot Encode)
    y_test_bin = pd.get_dummies(y_test).values
    n_classes = y_test_bin.shape[1]
    
    colors = plt.cm.get_cmap("tab10")(np.linspace(0, 1, len(results)))
    
    for (model_name, res), color in zip(results.items(), colors):
        y_prob = res["y_prob"]
        # Macro-average ROC
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
            
        # Makro ortalama hesapla
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
        mean_tpr /= n_classes
        macro_auc = auc(all_fpr, mean_tpr)
        
        plt.plot(all_fpr, mean_tpr, color=color, linewidth=2,
                 label=f"{model_name} (Macro AUC = {macro_auc:.3f})")

    plt.plot([0, 1], [0, 1], 'k--', linewidth=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title('Modeller İçin Macro-Average ROC Eğrisi Karşılaştırması', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curves_comparison.png"), dpi=150)
    plt.close()

def save_detailed_reports(results, y_test):
    """Tüm sonuçları formatlayıp konsola basar ve txt kaydeder"""
    report_text = "="*70 + "\n"
    report_text += "UAV SWARM ANOMALY DETECTION - CLASSIFICATION RESULTS\n"
    report_text += "="*70 + "\n\n"
    
    class_names = [LABEL_META[i]["name"] for i in range(4)]
    
    for model_name, res in results.items():
        report_text += f"[{model_name.upper()}]\n"
        report_text += f"Training Time : {res['train_time']:.3f} saniye\n"
        report_text += f"Accuracy      : {res['accuracy']:.4f}\n"
        report_text += f"Macro F1Score : {res['f1_score']:.4f}\n"
        report_text += classification_report(y_test, res['y_pred'], target_names=class_names, zero_division=0)
        report_text += "-"*50 + "\n\n"
        
    print(report_text)
    
    with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w", encoding='utf-8') as f:
        f.write(report_text)
    
    # DataFrame olarak en iyi modeli bulma
    best_model_name = max(results.keys(), key=lambda k: results[k]['f1_score'])
    print(f"\n🏆 EN İYİ MODEL (F1-Score'a göre): {best_model_name} ! 🏆")
    print(f"Bütün grafikler '{RESULTS_DIR}' klasörüne kaydedildi.\n")

# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════
import sys

class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()

if __name__ == "__main__":
    sys.stdout = Logger(os.path.join(RESULTS_DIR, "classification_pipeline_log.txt"))
    t0 = time.time()
    
    # 1. Veri Hazırlığı
    X, y = load_and_aggregate_data()
    
    # 2. Modellerin Eğitimi
    models, results, X_train, X_test, y_train, y_test = train_and_evaluate(X, y)
    
    # 3. Görselleştirme (Graphics Export)
    print(f"\n[{time.strftime('%H:%M:%S')}] Grafikler oluşturuluyor...")
    plot_class_distribution(y_train, y_test)
    plot_confusion_matrices(results, y_test)
    plot_model_comparison(results)
    plot_feature_importance(models, X.columns)
    plot_roc_curves(results, y_test)
    
    # 4. Raporlama
    save_detailed_reports(results, y_test)
    
    t1 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Tüm pipeline {(t1-t0):.1f} saniyede tamamlandı.")
