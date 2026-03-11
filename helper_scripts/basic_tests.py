import pandas as pd

# 1. CSV dosyasını oku
df = pd.read_csv('../dataset/uav_swarm_data.csv')

print(df.count())# 2. Label sütunu 1, 2 veya 3 olan satırları filtrele
# .isin() yöntemi listedeki değerlerden herhangi biriyle eşleşenleri getirir
filtrelenmis_df = df[df['Label'].isin([1, 2, 3])]

# 3. Sonucu görüntüle
print(filtrelenmis_df.count())

# İsteğe bağlı: Filtrelenmiş veriyi yeni bir CSV olarak kaydetmek isterseniz:
# filtrelenmiş_df.to_csv('filtrelenmis_sonuc.csv', index=False)