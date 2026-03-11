"""
Sürü Görselleştirme Scripti
============================
Her Label'dan (0-Normal, 1-Jamming, 2-Sensor Drift, 3-Hijacking) rastgele
birer sürü seçerek, dronların zaman serisi telemetrisini yan yana çizer.

Satırlar   : 4 sürü (her label'dan biri)
Sütunlar   : 7 temel metrik (Dist_to_Centroid, Velocity, Latency, RSSI, Pitch, Yaw, Roll)
Her grafik  : sürüdeki tüm dronların zaman serisini gösterir

Çıktı: swarm_comparison.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ── Veri yükleme ─────────────────────────────────────────────────────────────
print("Veri yükleniyor …")
df = pd.read_csv("../dataset/uav_swarm_data.csv")
print(f"  {len(df):,} satır, {df['Swarm_ID'].nunique()} sürü")

LABEL_MAP = {
    0: "Normal",
    1: "Jamming (Elektronik Harp)",
    2: "Sensor Drift (Teknik Arıza)",
    3: "Hijacking (Ele Geçirilme)",
}

LABEL_COLORS = {
    0: "#2ecc71",   # yeşil
    1: "#e74c3c",   # kırmızı
    2: "#f39c12",   # turuncu
    3: "#9b59b6",   # mor
}

# ── Her label'dan rastgele birer sürü seç ────────────────────────────────────
np.random.seed(123)
selected_swarms = {}
for lbl in sorted(LABEL_MAP.keys()):
    candidates = df[df["Label"] == lbl]["Swarm_ID"].unique()
    chosen     = np.random.choice(candidates)
    selected_swarms[lbl] = chosen
    n_drones = df[df["Swarm_ID"] == chosen]["UAV_ID"].nunique()
    print(f"  Label {lbl} ({LABEL_MAP[lbl]:<30}) → Swarm_ID = {chosen}  ({n_drones} dron)")

# ── Metrikler ────────────────────────────────────────────────────────────────
METRICS = [
    ("Dist_to_Centroid", "Sürü Merkezine Uzaklık (m)"),
    ("Latency",          "Gecikme (ms)"),
    ("RSSI",             "Sinyal Gücü (dBm)"),
    ("Velocity",         "Hız (m/s)"),
    ("Pitch",            "Pitch (°)"),
    ("Yaw",             "Yaw (°)"),
    ("Roll",             "Roll (°)")
]

N_ROWS = 4   # 4 label
N_COLS = len(METRICS)

# ── Figür oluştur ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(
    N_ROWS, N_COLS,
    figsize=(N_COLS * 4.5, N_ROWS * 3.5),
    constrained_layout=True,
)

fig.suptitle(
    "İHA Sürüsü Telemetri Karşılaştırması — 4 Farklı Senaryo",
    fontsize=16, fontweight="bold", y=1.01,
)

for row, lbl in enumerate(sorted(LABEL_MAP.keys())):
    swarm_id   = selected_swarms[lbl]
    swarm_data = df[df["Swarm_ID"] == swarm_id].copy()
    swarm_data = swarm_data.sort_values(["UAV_ID", "Timestamp"])

    color_base = LABEL_COLORS[lbl]
    drones     = sorted(swarm_data["UAV_ID"].unique())

    # Her dron için hafifçe farklı ton
    cmap = plt.cm.get_cmap(
        {"#2ecc71": "Greens", "#e74c3c": "Reds",
         "#f39c12": "Oranges", "#9b59b6": "Purples"}[color_base]
    )
    drone_colors = [cmap(0.3 + 0.6 * i / max(len(drones) - 1, 1))
                    for i in range(len(drones))]

    for col, (metric, ylabel) in enumerate(METRICS):
        ax = axes[row, col]

        for d_idx, uav_id in enumerate(drones):
            drone_ts = swarm_data[swarm_data["UAV_ID"] == uav_id]
            ax.plot(
                drone_ts["Timestamp"].values,
                drone_ts[metric].values,
                color=drone_colors[d_idx],
                alpha=0.45,
                linewidth=0.7,
            )

        # Eksen biçimlendirme
        ax.set_xlabel("Zaman (sn)", fontsize=8)
        if col == 0:
            ax.set_ylabel(
                f"Label {lbl}\n{LABEL_MAP[lbl]}",
                fontsize=9, fontweight="bold",
                color=color_base,
            )
        if row == 0:
            ax.set_title(ylabel, fontsize=10, fontweight="bold")

        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25)

        # Arka plan rengi (hafif ton)
        rgba = mcolors.to_rgba(color_base, alpha=0.04)
        ax.set_facecolor(rgba)

# ── Kaydet ───────────────────────────────────────────────────────────────────
output = "swarm_comparison.png"
fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
print(f"\nGörselleştirme kaydedildi → '{output}'")
plt.show()
