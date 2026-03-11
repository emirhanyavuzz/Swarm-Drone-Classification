"""
UAV Swarm Analiz Aracı  (v2 — Swarm Bazlı)
Kaynak: uav_swarm_data.csv

Desteklenen analizler:
  1. UAV bazlı zaman serisi   → plot_uav_timeseries(uav_df, uav_id)
  2. Sürü bazlı zaman serisi  → plot_swarm_timeseries(swarm_df, swarm_id)
  3. Sürü özet istatistikleri  → summarize_swarm(swarm_df, swarm_id)
  4. Tüm sürü listesi          → list_swarms(df)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ── Renk & etiket haritası ───────────────────────────────────────────────────
LABEL_META = {
    0: {"name": "Normal",       "color": "#2ecc71"},
    1: {"name": "Jamming",      "color": "#e74c3c"},
    2: {"name": "Sensor_Drift", "color": "#f39c12"},
    3: {"name": "Hijacking",    "color": "#9b59b6"},
}

ANOMALY_COLORS = {lbl: m["color"] for lbl, m in LABEL_META.items() if lbl != 0}


# ════════════════════════════════════════════════════════════════════════════════
# 1. VERİ YÜKLEME & HAZIRLAMA
# ════════════════════════════════════════════════════════════════════════════════

def load_and_prepare(path: str = "../dataset/uav_swarm_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path)

    df["Timestamp"]  = pd.to_numeric(df["Timestamp"],  errors="coerce")
    df["Swarm_ID"]   = pd.to_numeric(df["Swarm_ID"],   errors="coerce").astype("Int64")
    df["UAV_ID"]     = pd.to_numeric(df["UAV_ID"],     errors="coerce").astype("Int64")
    df["Label"]      = pd.to_numeric(df["Label"],      errors="coerce").astype("Int64")
    df["Label_Name"] = df["Label"].map({k: v["name"] for k, v in LABEL_META.items()})

    # Türetilmiş sütunlar
    df = df.sort_values(["Swarm_ID", "UAV_ID", "Timestamp"]).reset_index(drop=True)
    df["Jerk"] = df.groupby(["Swarm_ID", "UAV_ID"])["Accel"].diff()

    return df

# ── Seçici yardımcılar ───────────────────────────────────────────────────────

def get_uav(df: pd.DataFrame, uav_id: int,
            swarm_id: int | None = None) -> pd.DataFrame:
    """Belirli bir UAV'ın verilerini döndürür (opsiyonel sürü filtresi)."""
    mask = df["UAV_ID"] == uav_id
    if swarm_id is not None:
        mask &= df["Swarm_ID"] == swarm_id
    return df[mask].copy().reset_index(drop=True)

def get_swarm(df: pd.DataFrame, swarm_id: int) -> pd.DataFrame:
    """Belirli bir sürünün tüm verilerini döndürür."""
    return df[df["Swarm_ID"] == swarm_id].copy().reset_index(drop=True)

def list_swarms(df: pd.DataFrame) -> pd.DataFrame:
    """Tüm sürülerin kısa özetini döndürür."""
    summary = (
        df.groupby("Swarm_ID")
        .agg(
            UAV_Sayisi   = ("UAV_ID",     "nunique"),
            Kayit_Sayisi = ("Timestamp",  "count"),
            T_Baslangic  = ("Timestamp",  "min"),
            T_Bitis      = ("Timestamp",  "max"),
            Anomali_Var  = ("Label",      lambda x: int((x > 0).any())),
            Etiketler    = ("Label_Name", lambda x: ", ".join(sorted(x.dropna().unique()))),
        )
        .reset_index()
    )
    return summary


# ════════════════════════════════════════════════════════════════════════════════
# 2. UAV BAZLI GRAFİK  (tek drone, tüm zaman)
# ════════════════════════════════════════════════════════════════════════════════

def plot_uav_timeseries(uav_df: pd.DataFrame, uav_id: int,
                        swarm_id: int | None = None,
                        save: bool = True):
    """
    UAV'ın zaman serisi grafiği.

    Parameters
    ----------
    uav_df    : get_uav() ile filtrelenmiş DataFrame
    uav_id    : Gösterilecek UAV kimliği (başlık/dosya adı için)
    swarm_id  : Belirtilirse başlık ve dosya adına eklenir
    save      : True ise PNG olarak kaydedilir
    """
    metrics = [
        ("X",             "X Konumu (m)",       "steelblue"),
        ("Y",             "Y Konumu (m)",       "darkorange"),
        ("Z",             "Z Konumu (m)",       "forestgreen"),
        ("Velocity",      "Hız (m/s)",          "crimson"),
        ("Accel",         "İvme (m/s²)",        "mediumpurple"),
        ("Battery_Level", "Batarya (%)",        "gold"),
        ("Roll",          "Roll (°)",           "teal"),
    ]

    # Başlık & dosya adı
    if swarm_id is not None:
        title   = f"UAV-{uav_id} · Sürü {swarm_id} · Zaman Serisi"
        out_tag = f"uav_{uav_id}_swarm_{swarm_id}"
    else:
        title   = f"UAV-{uav_id} · Zaman Serisi Analizi (Tüm Sürüler)"
        out_tag = f"uav_{uav_id}_timeseries"

    fig, axes = plt.subplots(len(metrics), 1, figsize=(14, 18), sharex=True)
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.99)

    t = uav_df["Timestamp"]
    for ax, (col, ylabel, color) in zip(axes, metrics):
        ax.plot(t, uav_df[col], color=color, linewidth=0.9, alpha=0.85, zorder=2)
        for lbl, meta in LABEL_META.items():
            if lbl == 0:
                continue
            mask = uav_df["Label"] == lbl
            if mask.any():
                ax.scatter(t[mask], uav_df.loc[mask, col],
                           c=meta["color"], s=18, zorder=3,
                           edgecolors="white", linewidths=0.3)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)
        ax.tick_params(labelsize=8)

    axes[-1].set_xlabel("Zaman (s)", fontsize=10)
    _add_legend(fig)
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    if save:
        out = f"{out_tag}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"✅  Grafik kaydedildi → {out}")
    plt.show()

# ════════════════════════════════════════════════════════════════════════════════
# 3. SÜRÜ BAZLI GRAFİK  (tüm drone'lar, anomali renkli)
# ════════════════════════════════════════════════════════════════════════════════

def plot_swarm_timeseries(swarm_df: pd.DataFrame, swarm_id: int,
                          save: bool = True):
    """
    Bir sürüdeki tüm drone'ların 7 ana metriği aynı grafiklerde,
    her drone farklı opaklıkta çizilir; anomali noktaları renkli scatter ile
    üstüne bindirilir.
    """
    metrics = [
        ("Dist_to_Centroid", "Merkeze Uzaklık (m)"),
        ("Velocity",         "Hız (m/s)"),
        ("Accel",            "İvme (m/s²)"),
        ("Latency",          "Gecikme (ms)"),
        ("RSSI",             "Sinyal Gücü (dBm)"),
        ("Pitch",            "Pitch (°)"),
        ("Roll",             "Roll (°)"),
    ]

    uav_ids = sorted(swarm_df["UAV_ID"].unique())
    n_uav   = len(uav_ids)
    cmap    = plt.colormaps.get_cmap("tab20").resampled(max(n_uav, 2))

    fig, axes = plt.subplots(len(metrics), 1, figsize=(14, 20), sharex=True)
    fig.suptitle(
        f"Sürü {swarm_id} · Zaman Serisi  "
        f"({n_uav} UAV, {len(swarm_df)} kayıt)",
        fontsize=14, fontweight="bold", y=0.995,
    )

    for ax, (col, ylabel) in zip(axes, metrics):
        for idx, uid in enumerate(uav_ids):
            sub = swarm_df[swarm_df["UAV_ID"] == uid].sort_values("Timestamp")
            ax.plot(sub["Timestamp"], sub[col],
                    color=cmap(idx), linewidth=0.9, alpha=0.7,
                    label=f"UAV-{uid}", zorder=2)

        # Anomali scatter (tüm drone'lar, renk = anomali türü)
        for lbl, meta in LABEL_META.items():
            if lbl == 0:
                continue
            mask = swarm_df["Label"] == lbl
            if mask.any():
                ax.scatter(
                    swarm_df.loc[mask, "Timestamp"],
                    swarm_df.loc[mask, col],
                    c=meta["color"], s=22, zorder=4,
                    edgecolors="white", linewidths=0.3,
                )

        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)
        ax.tick_params(labelsize=8)

    axes[-1].set_xlabel("Zaman (s)", fontsize=10)
    _add_legend(fig)

    # UAV renk lejantı (yan panel)
    uav_patches = [mpatches.Patch(color=cmap(i), label=f"UAV-{uid}", alpha=0.8)
                   for i, uid in enumerate(uav_ids)]
    fig.legend(handles=uav_patches, loc="upper left", fontsize=7,
               title="UAV'lar", title_fontsize=7,
               framealpha=0.7, ncol=max(1, n_uav // 8))

    plt.tight_layout(rect=[0, 0, 1, 0.98])

    if save:
        out = f"swarm_{swarm_id}_timeseries.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"✅  Grafik kaydedildi → {out}")
    plt.show()


# ════════════════════════════════════════════════════════════════════════════════
# 4. SÜRÜ ÖZET İSTATİSTİĞİ
# ════════════════════════════════════════════════════════════════════════════════

def summarize_swarm(swarm_df: pd.DataFrame, swarm_id: int):
    print(f"\n{'─'*58}")
    print(f"  Sürü {swarm_id} · Özet")
    print(f"{'─'*58}")
    print(f"  Toplam kayıt   : {len(swarm_df)}")
    print(f"  UAV sayısı     : {swarm_df['UAV_ID'].nunique()}"
          f"  (ID'ler: {sorted(swarm_df['UAV_ID'].unique()[:10])}{'…' if swarm_df['UAV_ID'].nunique() > 10 else ''})")
    t_min = swarm_df["Timestamp"].min()
    t_max = swarm_df["Timestamp"].max()
    print(f"  Zaman aralığı  : {t_min:.1f}s – {t_max:.1f}s  "
          f"(süre: {t_max - t_min:.1f}s)")
    print()
    print("  Etiket dağılımı:")
    for name, cnt in swarm_df["Label_Name"].value_counts().items():
        print(f"    {name:<16}: {cnt:4d} kayıt")
    print()
    key_cols = ["Dist_to_Centroid", "Velocity", "Accel",
                "Pitch", "Roll", "Yaw", "Latency", "RSSI",
                "Neighbor_Count", "Battery_Level"]
    print("  UAV başına ortalama değerler:")
    print(
        swarm_df.groupby("UAV_ID")[key_cols]
        .mean()
        .round(2)
        .head(15)       # çok fazla dron varsa ilk 15'i göster
        .to_string()
    )
    if swarm_df["UAV_ID"].nunique() > 15:
        print(f"  … ve {swarm_df['UAV_ID'].nunique() - 15} UAV daha")
    print(f"{'─'*58}\n")


def summarize_uav(uav_df: pd.DataFrame, uav_id: int):
    print(f"\n{'─'*55}")
    print(f"  UAV-{uav_id} · Kayıt özeti")
    print(f"{'─'*55}")
    print(f"  Toplam kayıt  : {len(uav_df)}")
    print(f"  Zaman aralığı : {uav_df['Timestamp'].min():.1f}s – "
          f"{uav_df['Timestamp'].max():.1f}s")
    if "Swarm_ID" in uav_df.columns:
        swarms = sorted(uav_df["Swarm_ID"].unique())
        print(f"  Ait olduğu sürüler : {swarms[:10]}{'…' if len(swarms) > 10 else ''}")
    print()
    print("  Etiket dağılımı:")
    for name, cnt in uav_df["Label_Name"].value_counts().items():
        print(f"    {name:<16}: {cnt:4d} kayıt")
    print()
    key_cols = ["X", "Y", "Z", "Velocity", "Accel",
                "Roll", "Battery_Level", "Yaw", "Pitch",
                "Latency", "RSSI"]
    available = [c for c in key_cols if c in uav_df.columns]
    print("  Temel istatistikler:")
    print(uav_df[available].describe().round(3).to_string())
    print(f"{'─'*55}\n")


# ── Ortak lejant yardımcısı ──────────────────────────────────────────────────

def _add_legend(fig):
    patches = [
        mpatches.Patch(color=meta["color"], label=meta["name"])
        for lbl, meta in LABEL_META.items() if lbl != 0
    ]
    fig.legend(handles=patches, loc="upper right", fontsize=8,
               title="Anomali Türleri", title_fontsize=8,
               framealpha=0.8, ncol=2)


# ════════════════════════════════════════════════════════════════════════════════
# MAIN — örnek kullanım
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # ── Hedef parametreler ───────────────────────────────────────────────────
    TARGET_UAV_ID   = 2
    TARGET_SWARM_ID = 7   # None → anomali içeren ilk sürüyü otomatik seçer

    # ── Veri yükle ───────────────────────────────────────────────────────────
    df = load_and_prepare("../dataset/uav_swarm_data.csv")

    # ── Sürü listesi ─────────────────────────────────────────────────────────
    swarms = list_swarms(df)
    print("\n── Veri setindeki sürüler (ilk 10) ──────────────────────────────")
    print(swarms.head(10).to_string(index=False))

    # ── UAV analizi ──────────────────────────────────────────────────────────
    # Anomali içeren bir sürüden UAV seç
    if TARGET_SWARM_ID is None:
        anomaly_swarms = swarms[swarms["Anomali_Var"] == 1]["Swarm_ID"]
        TARGET_SWARM_ID = int(anomaly_swarms.iloc[0])
        print(f"\n[Otomatik seçim] Anomali içeren ilk sürü: Swarm_ID={TARGET_SWARM_ID}")

    uav_df = get_uav(df, TARGET_UAV_ID, swarm_id=TARGET_SWARM_ID)
    if len(uav_df) == 0:
        # Sürüde bu UAV_ID yoksa, sürüdeki ilk UAV'ı seç
        swarm_uavs = df[df["Swarm_ID"] == TARGET_SWARM_ID]["UAV_ID"].unique()
        TARGET_UAV_ID = int(sorted(swarm_uavs)[0])
        uav_df = get_uav(df, TARGET_UAV_ID, swarm_id=TARGET_SWARM_ID)
        print(f"  [Düzeltme] Sürü {TARGET_SWARM_ID}'de UAV-{TARGET_UAV_ID} seçildi")

    summarize_uav(uav_df, TARGET_UAV_ID)
    plot_uav_timeseries(uav_df, TARGET_UAV_ID, TARGET_SWARM_ID, save=True)

    # ── Sürü analizi ─────────────────────────────────────────────────────────
    swarm_df = get_swarm(df, TARGET_SWARM_ID)
    summarize_swarm(swarm_df, TARGET_SWARM_ID)
    plot_swarm_timeseries(swarm_df, TARGET_SWARM_ID, save=True)
