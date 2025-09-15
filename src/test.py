import pandas as pd

# Đọc lại file đã lưu
df_combined_denorm = pd.read_csv("output/combined_full_readable.csv")

print("Số cột:", len(df_combined_denorm.columns))
print("Tên cột:", list(df_combined_denorm.columns))

# Tỷ lệ thiếu từng cột
null_rates = df_combined_denorm.isna().mean().sort_values(ascending=False)
print("Tỷ lệ thiếu dữ liệu theo cột:\n", null_rates.head(10))

# Đối chiếu sau khi đọc lại file đã lưu (TSV hoặc CSV)
df_check = pd.read_csv("output/combined_full_readable.tsv", sep="\t")
print("Hình dạng gốc:", df_combined_denorm.shape, " — Đọc lại:", df_check.shape)