"""
UAV Swarm Anomaly Detection – Sentetik Veri Seti Üretici  (v2 — Streaming Telemetry)
=====================================================================================
BIL 476/573 Veri Madenciliği (Data Mining) Akademik Projesi

Sürü Hiyerarşisi
-----------------
  • 1 500 farklı sürü  (Swarm_ID  1 … 1500)
  • Her sürüde 10–100 dron  (normal dağılıma uygun)
  • Her drondan 50 zaman adımında akan telemetri verisi (stream)
  • Timestamp'lere saat jitter'ı eklenerek ağ gecikmesi simüle edilir

Etiketler (Swarm bazlı – tüm dronlar aynı label)
--------------------------------------------------
  0  Normal          – %85   (1 275 sürü)
  1  Jamming         – %5    (  75 sürü)  – Elektronik Harp
  2  Sensor_Drift    – %5    (  75 sürü)  – Teknik Arıza
  3  Hijacking       – %5    (  75 sürü)  – Ele Geçirilme

Anomali Mantığı
----------------
Her anomalili sürüde, sürünün %20–%50'si arası rastgele dron alt kümesi
anomali davranışı sergiler.  Geri kalan dronlar normal parametrelerde
uçar; ancak sürünün Label'ı yine o anomali kodudur.

Anomali zaman boyutunda da gerçekçidir:
  • Jamming     → belirli bir t_onset anından sonra başlar (kademeli bozulma)
  • Sensor Drift→ drift zamanla büyür (kümülatif kayma)
  • Hijacking   → t_onset'ten sonra sapma artar

Çıktı: uav_swarm_data.csv
"""

import numpy as np
import pandas as pd

# ── Tekrar-Üretilebilirlik ──────────────────────────────────────────────────
RNG = np.random.default_rng(42)

# ── Sabitler ────────────────────────────────────────────────────────────────
TOTAL_SWARMS     = 1_500
NORMAL_RATIO     = 0.90 # Normal sürü sayısı arttırıldı (0.85 -> 0.90)
N_TIMESTAMPS     = 50              # her dron için zaman adımı sayısı

N_NORMAL       = int(TOTAL_SWARMS * NORMAL_RATIO)          # 1 275
N_ANOMALY      = TOTAL_SWARMS - N_NORMAL                    #   225
N_PER_ANOMALY  = N_ANOMALY // 3                             #    75


# ── Sürü boyutu: N(55, 15), [10, 100] ──────────────────────────────────────
def _swarm_size():
    return int(np.clip(RNG.normal(55, 15), 10, 100))


# ═══════════════════════════════════════════════════════════════════════════
# Yardımcı Fonksiyonlar
# ═══════════════════════════════════════════════════════════════════════════
def _rand(n, lo, hi):          return RNG.uniform(lo, hi, n)
def _norm(n, mu, sig):         return RNG.normal(mu, sig, n)
def _rint(n, lo, hi):          return RNG.integers(lo, hi + 1, n)
def _clip(a, lo, hi):          return np.clip(a, lo, hi)


def _battery_series(n_steps, start_val, drain_rate):
    """Zaman boyunca azalan batarya seviyesi üret."""
    vals = start_val - drain_rate * np.arange(n_steps) + _norm(n_steps, 0, 0.3)
    return _clip(vals, 2, 100)


# ═══════════════════════════════════════════════════════════════════════════
# Zaman-Serisi Feature Üretim Fonksiyonları
# ═══════════════════════════════════════════════════════════════════════════
# Her fonksiyon TEK bir dron için n_steps zaman adımı üretir.
# Bu sayede zaman boyutunda tutarlı (otokorelasyonlu) veri elde edilir.

def _gen_normal_drone(n_steps, centroid, base_ts):
    """
    Normal uçuş: kompakt formasyon, stabil sensörler, güçlü sinyal.
    Pozisyon zaman boyunca hafif random walk ile değişir.
    """
    cx, cy, cz = centroid

    # Pozisyon: random walk (zaman boyutunda tutarlı hareket)
    X = cx + np.cumsum(_norm(n_steps, 0, 0.5))
    Y = cy + np.cumsum(_norm(n_steps, 0, 0.5))
    Z = cz + np.cumsum(_norm(n_steps, 0, 0.15))
    # Formasyondan çok uzaklaşmaması için merkeze doğru çekim
    X = cx + (X - cx) * 0.95
    Y = cy + (Y - cy) * 0.95
    Z = cz + (Z - cz) * 0.95
    # Küçük noise
    X += _norm(n_steps, 0, 0.3)
    Y += _norm(n_steps, 0, 0.3)
    Z += _norm(n_steps, 0, 0.1)

    dist = np.sqrt((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)

    vel   = _clip(_norm(n_steps, 15, 6.0),  5,  25)   # Devasa hız varyansı
    acc   = _clip(_norm(n_steps,  0, 4.0),  -8,  8)   # İvme spike'larına izin ver

    yaw   = _norm(n_steps, 0, 25) # Devasa rotasyon gürültüsü
    pitch = _clip(_norm(n_steps, 2, 8),  -25,  25) 
    roll  = _clip(_norm(n_steps, 0, 8),  -25,  25)

    bat_start  = RNG.uniform(85, 100)
    drain_rate = RNG.uniform(0.05, 0.15)
    bat = _battery_series(n_steps, bat_start, drain_rate)

    # Daha büyük "normal" varyanslar
    lat   = _clip(_norm(n_steps, 35, 30),     5,  200) 
    rssi  = _clip(_norm(n_steps, -60, 20),  -95, -20) 
    nb    = _clip(_rint(n_steps, 2, 9),      0,  99)  

    # Timestamp jitter: ±0.0–2.0 sn arası dalgalanma (ağ gecikmesi simülasyonu)
    ts = base_ts + _rand(n_steps, -0.8, 2.0)

    return ts, X, Y, Z, dist, vel, acc, yaw, pitch, roll, bat, lat, rssi, nb


def _gen_jamming_drone(n_steps, centroid, base_ts):
    """
    Jamming (Elektronik Harp) — anomalili dron:
      • Belirli bir t_onset'ten sonra Latency ↑↑, RSSI ↓↓, Neighbor ↓↓
      • Bozulma kademeli olarak artar (ani geçiş değil, rampa)
    """
    cx, cy, cz = centroid

    # Pozisyon: biraz daha dağınık (iletişim kopunca kontrol açılır)
    X = cx + np.cumsum(_norm(n_steps, 0, 0.8))
    Y = cy + np.cumsum(_norm(n_steps, 0, 0.8))
    Z = cz + np.cumsum(_norm(n_steps, 0, 0.3))
    X = cx + (X - cx) * 0.93
    Y = cy + (Y - cy) * 0.93
    Z = cz + (Z - cz) * 0.93
    X += _norm(n_steps, 0, 0.5)
    Y += _norm(n_steps, 0, 0.5)
    Z += _norm(n_steps, 0, 0.2)

    dist = np.sqrt((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)

    vel   = _clip(_norm(n_steps, 14, 2.5),   8,  22)
    acc   = _clip(_norm(n_steps,  0, 0.6),  -2.5, 2.5)

    yaw   = _norm(n_steps, 0, 10)
    pitch = _clip(_norm(n_steps, 2, 3),    -15,  15)
    roll  = _clip(_norm(n_steps, 0, 3),    -15,  15)

    bat_start  = RNG.uniform(80, 100)
    drain_rate = RNG.uniform(0.06, 0.18)
    bat = _battery_series(n_steps, bat_start, drain_rate)

    # ── Jamming onset: rastgele bir zaman adımından sonra bozulma başlar ──
    t_onset = RNG.integers(5, 25)  # 5–25. adım arası
    ramp = np.zeros(n_steps)
    ramp[t_onset:] = np.linspace(0, 1, n_steps - t_onset)

    # Latency: normal → 60-120 ms arası fırlama 
    lat_normal  = _clip(_norm(n_steps, 35, 30), 5, 200)
    lat_jammed  = _clip(_norm(n_steps, 60, 20), 40, 120)
    lat = lat_normal * (1 - ramp) + lat_jammed * ramp

    # RSSI: normal → -75 dBm altına düşme
    rssi_normal = _clip(_norm(n_steps, -60, 20), -95, -20)
    rssi_jammed = _clip(_norm(n_steps, -75, 8), -85, -65)
    rssi = rssi_normal * (1 - ramp) + rssi_jammed * ramp

    # Neighbor: normal → 3-5 arası düşme (Eskiden 0-2 idi)
    nb_normal = _rint(n_steps, 5, 9)
    nb_jammed = _rint(n_steps, 2, 5)
    nb = np.where(ramp > 0.3, nb_jammed, nb_normal).astype(int)
    nb = _clip(nb, 0, 99)

    ts = base_ts + _rand(n_steps, -0.8, 2.0)
    # Jamming sırasında timestamp jitter daha da artar
    ts[t_onset:] += _rand(n_steps - t_onset, 0, 3.0)

    return ts, X, Y, Z, dist, vel, acc, yaw, pitch, roll, bat, lat, rssi, nb


def _gen_sensor_drift_drone(n_steps, centroid, base_ts):
    """
    Sensor Drift (Teknik Arıza) — anomalili dron:
      • Pitch/Roll zamanla fiziksel limitleri zorlar (kümülatif drift)
      • Accel'de düzensiz sıçramalar (%30 olasılık)
      • Ağ verileri (RSSI, Latency) normal kalır
    """
    cx, cy, cz = centroid

    X = cx + np.cumsum(_norm(n_steps, 0, 0.6))
    Y = cy + np.cumsum(_norm(n_steps, 0, 0.6))
    Z = cz + np.cumsum(_norm(n_steps, 0, 0.2))
    X = cx + (X - cx) * 0.94
    Y = cy + (Y - cy) * 0.94
    Z = cz + (Z - cz) * 0.94
    X += _norm(n_steps, 0, 0.4)
    Y += _norm(n_steps, 0, 0.4)

    dist = np.sqrt((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)

    vel = _clip(_norm(n_steps, 15, 2), 8, 22)

    # ── Accel sıçramaları (%20 olasılıkla daha küçük spike'lar) ──
    base_acc = _norm(n_steps, 0, 0.8)
    spike_mask = RNG.random(n_steps) < 0.20
    spikes = RNG.choice([-1, 1], n_steps) * _rand(n_steps, 2, 6) * spike_mask
    acc = _clip(base_acc + spikes, -10, 10)

    # ── Pitch / Roll kümülatif drift (zamanla büyüyen kayma) ──
    t_onset = RNG.integers(5, 20)
    drift_ramp = np.zeros(n_steps)
    drift_ramp[t_onset:] = np.linspace(0, 1, n_steps - t_onset)

    drift_dir_pitch = RNG.choice([-1, 1])
    drift_dir_roll  = RNG.choice([-1, 1])

    yaw   = _norm(n_steps, 0, 25)
    pitch = _clip(
        _norm(n_steps, 2, 8) + drift_dir_pitch * drift_ramp * RNG.uniform(4, 12),
        -25, 25
    )
    roll = _clip(
        _norm(n_steps, 0, 8) + drift_dir_roll * drift_ramp * RNG.uniform(4, 12),
        -25, 25
    )

    bat_start  = RNG.uniform(78, 100)
    drain_rate = RNG.uniform(0.08, 0.20)
    bat = _battery_series(n_steps, bat_start, drain_rate)

    # Ağ verileri dalgalı ama normal limite yakın
    lat  = _clip(_norm(n_steps, 35, 30),   5,  200)
    rssi = _clip(_norm(n_steps, -60, 20), -95, -20)
    nb   = _clip(_rint(n_steps, 2, 9),     0,  99)

    ts = base_ts + _rand(n_steps, -0.8, 2.0)

    return ts, X, Y, Z, dist, vel, acc, yaw, pitch, roll, bat, lat, rssi, nb


def _gen_hijacking_drone(n_steps, centroid, base_ts):
    """
    Hijacking (Ele Geçirilme) — anomalili dron:
      • t_onset'ten sonra sürü merkezinden uzaklaşır (Dist_to_Centroid ↑↑)
      • Sapma akıllı: Velocity, Battery, Accel normal kalır
      • Yaw farklı heading'e kilitlenir
    """
    cx, cy, cz = centroid

    # ── Sapma zamanlaması ──
    t_onset = RNG.integers(5, 20)
    ramp = np.zeros(n_steps)
    ramp[t_onset:] = np.linspace(0, 1, n_steps - t_onset)

    # Çok, çok hafif bir sapma (zar zor belli olacak)
    escape_angle = RNG.uniform(0, 2 * np.pi)
    max_drift    = RNG.uniform(4, 12) # Eskiden 10-25 idi (azaltıldı)

    # Onset öncesi: normal pozisyon; onset sonrası: radyal sapma
    X_base = cx + np.cumsum(_norm(n_steps, 0, 0.5))
    Y_base = cy + np.cumsum(_norm(n_steps, 0, 0.5))
    Z_base = cz + np.cumsum(_norm(n_steps, 0, 0.15))
    X_base = cx + (X_base - cx) * 0.95
    Y_base = cy + (Y_base - cy) * 0.95
    Z_base = cz + (Z_base - cz) * 0.95

    # Sapma vektörü (artık daha yumuşak)
    X = X_base + ramp * max_drift * np.cos(escape_angle) + _norm(n_steps, 0, 0.4)
    Y = Y_base + ramp * max_drift * np.sin(escape_angle) + _norm(n_steps, 0, 0.4)
    Z = Z_base + ramp * RNG.uniform(1, 4) + _norm(n_steps, 0, 0.2)

    dist = np.sqrt((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)

    # Kasıtlı olarak "normal" kinematik (akıllı sapma)
    vel   = _clip(_norm(n_steps, 16, 1.5),  12,  21)
    acc   = _clip(_norm(n_steps,  0, 0.4),  -1.5, 1.5)

    # Yaw: onset sonrası farklı heading'e kilitlenir
    yaw_normal  = _norm(n_steps, 0, 5)
    yaw_hijack  = _norm(n_steps, np.degrees(escape_angle), 3)
    yaw = yaw_normal * (1 - ramp) + yaw_hijack * ramp

    pitch = _clip(_norm(n_steps, 3, 2),  -12,  12)
    roll  = _clip(_norm(n_steps, 0, 2),  -12,  12)

    bat_start  = RNG.uniform(85, 100)
    drain_rate = RNG.uniform(0.04, 0.12)
    bat = _battery_series(n_steps, bat_start, drain_rate)

    lat  = _clip(_norm(n_steps, 35, 30),   5,  200)
    rssi = _clip(_norm(n_steps, -60, 20), -95, -20)
    nb   = _clip(_rint(n_steps, 2, 9),     0,  99)

    ts = base_ts + _rand(n_steps, -0.8, 2.0)

    return ts, X, Y, Z, dist, vel, acc, yaw, pitch, roll, bat, lat, rssi, nb


# ═══════════════════════════════════════════════════════════════════════════
# Ana Sürü Üretim Fonksiyonu
# ═══════════════════════════════════════════════════════════════════════════

def generate_swarm_dataset():
    """
    1 500 sürü × N dron × 50 zaman adımı → streaming telemetri veri seti.

    Her sürüde her dron 50 zaman adımında telemetri gönderir.
    Timestamp'ler gerçekçi jitter içerir (ağ gecikmesi simülasyonu).
    """

    # ── Sürü etiketlerini ata ────────────────────────────────────────────
    labels = np.array(
        [0] * N_NORMAL +
        [1] * N_PER_ANOMALY +
        [2] * N_PER_ANOMALY +
        [3] * N_PER_ANOMALY
    )
    remaining = TOTAL_SWARMS - len(labels)
    if remaining > 0:
        labels = np.concatenate([labels, np.zeros(remaining, dtype=int)])
    RNG.shuffle(labels)

    all_rows = []

    for swarm_idx in range(TOTAL_SWARMS):
        swarm_id  = swarm_idx + 1
        n_drones  = _swarm_size()
        label     = int(labels[swarm_idx])

        # Sürü merkezi (her sürü farklı bölgede operasyon yapar)
        centroid = (
            RNG.uniform(-500, 500),
            RNG.uniform(-500, 500),
            RNG.uniform(50, 200),
        )

        # ── Temel zaman damgaları: 1, 2, 3 … 50 saniye ─────────────────
        base_timestamps = np.arange(1, N_TIMESTAMPS + 1, dtype=float)

        # ── Anomalili dronları belirle ──────────────────────────────────
        if label != 0:
            # Anomalili dron oranını iyice düşürüyoruz ki sürü geneline etkisi azalsın (Örn: %5 - %15)
            # Böylece aggregation işlemi (mean) sonucu normal sürülere çok daha yakın çıkacak
            anomaly_ratio = RNG.uniform(0.05, 0.15) 
            n_anomalous   = max(1, int(n_drones * anomaly_ratio))
            anomalous_set = set(RNG.choice(n_drones, size=n_anomalous, replace=False))
        else:
            anomalous_set = set()

        # ── Generator seçimi ────────────────────────────────────────────
        gen_anomaly_fn = {
            1: _gen_jamming_drone,
            2: _gen_sensor_drift_drone,
            3: _gen_hijacking_drone,
        }.get(label)

        # ── Her dron için zaman serisi üret ─────────────────────────────
        for drone_idx in range(n_drones):
            uav_id    = drone_idx + 1
            unique_id = f"{swarm_id}-{uav_id}"

            is_anomalous = drone_idx in anomalous_set

            if is_anomalous and gen_anomaly_fn is not None:
                ts, X, Y, Z, dist, vel, acc, yaw, pitch, roll, bat, lat, rssi, nb = \
                    gen_anomaly_fn(N_TIMESTAMPS, centroid, base_timestamps)
                drone_label = label          # anomali davranışı gösteren dron → gerçek label
            else:
                ts, X, Y, Z, dist, vel, acc, yaw, pitch, roll, bat, lat, rssi, nb = \
                    _gen_normal_drone(N_TIMESTAMPS, centroid, base_timestamps)
                drone_label = 0              # normal uçuş → label 0

            drone_df = pd.DataFrame({
                "Unique_ID"       : unique_id,
                "Swarm_ID"        : swarm_id,
                "UAV_ID"          : uav_id,
                "Timestamp"       : np.round(ts, 4),
                "X"               : np.round(X, 3),
                "Y"               : np.round(Y, 3),
                "Z"               : np.round(Z, 3),
                "Dist_to_Centroid": np.round(dist, 3),
                "Velocity"        : np.round(vel, 3),
                "Accel"           : np.round(acc, 4),
                "Yaw"             : np.round(yaw, 2),
                "Pitch"           : np.round(pitch, 2),
                "Roll"            : np.round(roll, 2),
                "Battery_Level"   : np.round(bat, 2),
                "Latency"         : np.round(lat, 2),
                "RSSI"            : np.round(rssi, 2),
                "Neighbor_Count"  : nb.astype(int),
                "Label"           : drone_label,
            })
            all_rows.append(drone_df)

        # İlerleme göstergesi
        if (swarm_idx + 1) % 100 == 0:
            print(f"  ✓ {swarm_idx + 1:>5}/{TOTAL_SWARMS} sürü üretildi …")

    return pd.concat(all_rows, ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# Ana Çalıştırma Bloğu
# ═══════════════════════════════════════════════════════════════════════════

import sys
import os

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
    os.makedirs("../results", exist_ok=True)
    sys.stdout = Logger("../results/dataset_generation_log.txt")
    
    print("=" * 70)
    print("İHA Sürüsü Sentetik Veri Seti Üretici  (v2 — Streaming Telemetry)")
    print("=" * 70)
    print(f"  Toplam Sürü       : {TOTAL_SWARMS:,}")
    print(f"  Zaman adımı/dron  : {N_TIMESTAMPS}")
    print(f"    Normal  (Label 0) : {N_NORMAL:,}  ({N_NORMAL/TOTAL_SWARMS*100:.0f}%)")
    print(f"    Jamming (Label 1) : {N_PER_ANOMALY}  ({N_PER_ANOMALY/TOTAL_SWARMS*100:.0f}%)")
    print(f"    Sensor  (Label 2) : {N_PER_ANOMALY}  ({N_PER_ANOMALY/TOTAL_SWARMS*100:.0f}%)")
    print(f"    Hijack  (Label 3) : {N_PER_ANOMALY}  ({N_PER_ANOMALY/TOTAL_SWARMS*100:.0f}%)")
    print(f"  Dron/Sürü          : 10 – 100  (N(55,15) dağılımı)")
    print(f"  Tahmini satır      : ~{TOTAL_SWARMS * 55 * N_TIMESTAMPS:,}")
    print("-" * 70)

    df = generate_swarm_dataset()

    # ── Swarm_ID'ye göre sırala, sonra UAV_ID, sonra Timestamp ──────────
    df = df.sort_values(
        by=["Swarm_ID", "UAV_ID", "Timestamp"],
        ascending=True
    ).reset_index(drop=True)

    # ── CSV'ye kaydet ───────────────────────────────────────────────────
    output_path = "../dataset/uav_swarm_data.csv"
    df.to_csv(output_path, index=False)

    # ═══════════════════════════════════════════════════════════════════
    # Doğrulama Raporu
    # ═══════════════════════════════════════════════════════════════════
    LABEL_MAP = {0: "Normal", 1: "Jamming", 2: "Sensor_Drift", 3: "Hijacking"}

    print(f"\n{'=' * 70}")
    print(f"Veri seti kaydedildi → '{output_path}'")
    print(f"    Boyut (shape)    : {df.shape}")
    print(f"    Sütunlar         : {list(df.columns)}")

    # ── Sürü bazlı anomali dağılımı ────────────────────────────────────
    # Artık label dron bazlı: anomali içeren sürülerde bazı dronlar 0, bazıları 1/2/3
    swarm_has_anomaly = df.groupby("Swarm_ID")["Label"].apply(lambda x: (x > 0).any())
    n_anomaly_swarms = swarm_has_anomaly.sum()
    n_normal_swarms  = (~swarm_has_anomaly).sum()
    print(f"\n── Sürü bazlı anomali dağılımı ────────────────────────────────")
    print(f"    Toplam sürü sayısı       : {len(swarm_has_anomaly)} → "
          f"{'OK ✓' if len(swarm_has_anomaly) == TOTAL_SWARMS else 'HATA ✗'}")
    print(f"    Tamamen normal sürüler   : {n_normal_swarms}")
    print(f"    Anomali içeren sürüler   : {n_anomaly_swarms}")

    # ── Dron bazlı label dağılımı (anomali sürülerde) ────────────────
    print(f"\n── Dron bazlı Label ataması ────────────────────────────────────")
    print(f"    ℹ  Sadece anomali davranışı gösteren dronlar 1/2/3 label alır,")
    print(f"       aynı sürüdeki normal dronlar label=0 olarak işaretlenir.")

    # ── Timestamp istatistikleri ────────────────────────────────────────
    ts_per_drone = df.groupby(["Swarm_ID", "UAV_ID"])["Timestamp"].count()
    print(f"\n── Dron başına zaman adımı ─────────────────────────────────────")
    print(f"    Min : {ts_per_drone.min()}")
    print(f"    Max : {ts_per_drone.max()}")
    print(f"    Ort : {ts_per_drone.mean():.1f}")

    # ── Satır bazlı Label dağılımı ──────────────────────────────────────
    print(f"\n── Satır bazlı Label dağılımı ──────────────────────────────────")
    row_dist = df["Label"].value_counts().sort_index()
    for lbl, cnt in row_dist.items():
        print(f"    {lbl} ({LABEL_MAP[lbl]:<15}) : {cnt:>8,}  "
              f"({cnt/len(df)*100:.1f}%)")

    # ── Temel feature ortalamaları ──────────────────────────────────────
    key_cols = [
        "Dist_to_Centroid", "Velocity", "Accel",
        "Pitch", "Roll", "Latency", "RSSI", "Neighbor_Count", "Battery_Level"
    ]
    print(f"\n── Sınıf bazlı temel feature ortalamaları ─────────────────────")
    summary = df.groupby("Label")[key_cols].mean().round(2)
    summary.index = [f"{i} ({LABEL_MAP[i]})" for i in summary.index]
    print(summary.to_string())

    # ── Dron sayısı istatistikleri ──────────────────────────────────────
    drones_per_swarm = df.groupby("Swarm_ID")["UAV_ID"].nunique()
    print(f"\n── Sürü başına dron istatistikleri ─────────────────────────────")
    print(f"    Min : {drones_per_swarm.min()}")
    print(f"    Max : {drones_per_swarm.max()}")
    print(f"    Ort : {drones_per_swarm.mean():.1f}")
    print(f"    Std : {drones_per_swarm.std():.1f}")

    print(f"\n{'=' * 70}")
    print(f"Toplam satır sayısı: {len(df):,}")
    print("Tamamlandı ✓")
