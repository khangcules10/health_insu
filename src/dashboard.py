import streamlit as st
import pandas as pd
import plotly.express as px

# Load dữ liệu
df_all = pd.read_csv("output/suspicious_cases_readable.csv")
df_all['suspicious_reason'] = df_all['suspicious_reason'].fillna("Cần xem xét thủ công")

# Tổng số case (giả sử bạn có file tổng hợp, nếu không thì lấy từ claims.csv)
try:
    df_claims = pd.read_csv("dataset/claims.csv")
    total_cases = len(df_claims)
except:
    total_cases = len(df_all)  # fallback

suspect_cases = len(df_all)

# Biểu đồ tròn
pie_data = pd.DataFrame({
    "Loại": ["Nghi ngờ", "Bình thường"],
    "Số lượng": [suspect_cases, total_cases - suspect_cases]
})

fig_pie = px.pie(pie_data, names="Loại", values="Số lượng", title="Tổng số case & số case nghi ngờ")

# Biểu đồ cột: Thống kê lý do nghi ngờ
from collections import Counter
reasons = []
for r in df_all['suspicious_reason']:
    for reason in r.split(";"):
        reasons.append(reason.strip())
reason_counts = Counter(reasons)
reason_df = pd.DataFrame(reason_counts.items(), columns=["Lý do nghi ngờ", "Số lượng"]).sort_values("Số lượng", ascending=False)

top_n = 5
reason_df = reason_df.head(top_n)

fig_bar = px.bar(
    reason_df,
    x="Lý do nghi ngờ",
    y="Số lượng",
    title=f"Top {top_n} loại case nghi ngờ phổ biến",
    width=900,  # tăng chiều rộng
    height=800
)
fig_bar.update_layout(
    xaxis_tickangle=-60,
    xaxis_tickfont=dict(size=14),
    yaxis_tickfont=dict(size=14),
    margin=dict(b=150)  # tăng khoảng cách dưới nếu nhãn dài
)
# Giao diện Streamlit
st.title("Dashboard Phát hiện bất thường trong dữ liệu bảo hiểm")

st.plotly_chart(fig_pie, use_container_width=True)
st.plotly_chart(fig_bar, use_container_width=True)

st.write("### Danh sách các case nghi ngờ")
st.dataframe(df_all)