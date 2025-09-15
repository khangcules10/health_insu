import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from preprocessing import load_and_clean_data, normalize_data, denormalize_data
import multiprocessing as mp

def train_isolation_forest(df, contamination=0.05):
    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(df)
    return model, pd.Series(model.predict(df), index=df.index)

def get_reason(row_normalized, row_original, numeric_columns, df_combined):
    reasons = []
    col_map = {
        "claim_amount": "Số tiền yêu cầu",
        "payment_amount": "Số tiền thanh toán",
        # thêm các cột khác nếu cần
    }
    # Không cho phép các cột liên quan 'status' lọt vào vòng Z-score
    safe_numeric_cols = [c for c in numeric_columns if "status" not in str(c).lower()]

    # 1) Giá trị vượt chuẩn ở các cột số
    for col in safe_numeric_cols:
        try:
            if abs(row_normalized[col]) > 2:
                val = row_original[col]
                if isinstance(val, (int, float)):
                    reasons.append(f"{col_map.get(col, col)} bất thường")
                else:
                    reasons.append(f"{col_map.get(col, col)} bất thường")
        except Exception:
            pass

    # 2) Tương quan bất hợp lý claim vs payment
    try:
        if row_original['claim_amount'] > row_original['payment_amount'] * 1.5:
            reasons.append("Tiền yêu cầu cao hơn nhiều so với tiền thanh toán")
    except Exception:
        pass

    # 2b) Rule nghiệp vụ dựa trên `status` gốc (không dùng status_encoded)
    try:
        status = str(row_original.get('status', '')).strip().lower()
        approved_alias = {"approved", "chấp nhận", "đã duyệt", "accept"}
        if status in approved_alias and float(row_original['payment_amount']) == 0:
            reasons.append("Chấp nhận nhưng không thanh toán")
    except Exception:
        pass

    # 3) Provider hiếm nhưng claim lớn
    try:
        provider_id = row_original['provider_id']
        if provider_id in df_combined['provider_id'].values:
            provider_count = df_combined['provider_id'].value_counts()
            if provider_count.get(provider_id, 0) == 1 and row_original['claim_amount'] > 50000:
                reasons.append("Người cung cấp hiếm gặp nhưng có giao dịch lớn")
    except Exception:
        pass

    # 4) Thời gian xử lý quá dài
    try:
        claim_date = pd.to_datetime(row_original['claim_date'])
        payment_date = pd.to_datetime(row_original['payment_date'])
        if (payment_date - claim_date).days > 90:
            reasons.append("Thời gian xử lý quá lâu")
    except Exception:
        pass

    # 5) Nằm ngoài IQR theo claim_amount
    try:
        q1 = df_combined['claim_amount'].quantile(0.25)
        q3 = df_combined['claim_amount'].quantile(0.75)
        iqr = q3 - q1
        if (row_original['claim_amount'] < (q1 - 1.5 * iqr)) or \
           (row_original['claim_amount'] > (q3 + 1.5 * iqr)):
            reasons.append("Tiền thanh toán nằm ngoài phạm vi bình thường của dữ liệu")
    except Exception:
        pass

    return '; '.join(reasons) if reasons else "Cần xem xét thủ công"


def evaluate_model(model, X, y_pred):
    # Silhouette Score
    silhouette_avg = silhouette_score(X, y_pred)
    print(f"Silhouette Score: {silhouette_avg:.4f}")

    # Precision@k
    k = 100  # Số lượng trường hợp bất thường hàng đầu cần kiểm tra
    anomaly_scores = -model.decision_function(X)
    top_k_indices = np.argsort(anomaly_scores)[-k:]
    precision_at_k = sum(y_pred[top_k_indices] == -1) / k
    print(f"Precision@{k}: {precision_at_k:.4f}")

def process_chunk(chunk, df_combined, df_original, numeric_columns):
    return chunk.apply(
        lambda row: get_reason(df_combined.loc[row.name], df_original.loc[row.name], numeric_columns, df_original),
        axis=1
    )

def parallel_get_reason(df_anomalies_denorm, df_combined, df_original, numeric_columns):
    num_cores = mp.cpu_count()
    pool = mp.Pool(num_cores)
    chunks = np.array_split(df_anomalies_denorm, num_cores)
    results = pool.starmap(process_chunk, [(chunk, df_combined, df_original, numeric_columns) for chunk in chunks])
    pool.close()
    pool.join()
    return pd.concat(results)

if __name__ == "__main__":
    # 1. Load and clean data
    df_claims = load_and_clean_data("dataset/claims.csv")
    df_patients = load_and_clean_data("dataset/patients.csv")
    df_payments = load_and_clean_data("dataset/payments.csv")
    df_providers = load_and_clean_data("dataset/providers.csv")

    # 2. Merge
    df_combined = df_claims \
        .merge(df_patients, on="patient_id", how="left") \
        .merge(df_payments, on=["claim_id", "patient_id", "provider_id"], how="left", suffixes=('', '_pay')) \
        .merge(df_providers, on="provider_id", how="left", suffixes=('', '_prov'))

    # 3. Save original
    df_original = df_combined.copy()

    # In ra thông tin về các cột
    print("*********************************************")
    print("Tổng số cột sau merge:", df_combined.shape[1])
    
    
    print("*********************************************")

    # 4. Select numeric columns, excluding ID columns and các cột không cần thiết
    exclude_cols = [
    'status_encoded_pay', 'status_encoded', 'gender_encoded', 'state_encoded', 'specialty_encoded',
    'claim_amount_pay', 'payment_amount_pay',
    'payment_id', 'claim_id', 'patient_id', 'provider_id'
]
    numeric_columns = df_combined.select_dtypes(include=['float64', 'int64']).columns.tolist()
    numeric_columns = [col for col in numeric_columns if col not in exclude_cols and df_combined[col].notna().sum() > 0]

    # 5. Define categorical columns
    categorical_columns = ['status_encoded', 'gender_encoded', 'state_encoded', 'specialty_encoded']

    # 6. Fill missing values in numeric columns
    imputer = SimpleImputer(strategy='mean')
    df_combined[numeric_columns] = imputer.fit_transform(df_combined[numeric_columns])

    # 7. Normalize numeric columns
    df_combined, normalization_params = normalize_data(df_combined, numeric_columns)

    # 8. Combine numeric and categorical columns for Isolation Forest
    features_for_isolation_forest = numeric_columns + categorical_columns

    # 9. Train Isolation Forest
    features_df = df_combined[features_for_isolation_forest].copy()
    model, df_combined['anomaly'] = train_isolation_forest(features_df, contamination=0.05)

    # 10. Get anomalies
    df_anomalies = df_combined[df_combined['anomaly'] == -1].copy()

    # 11. Denormalize for readability
    df_anomalies_denorm = denormalize_data(df_anomalies, normalization_params)

    # 12. Lý do nghi ngờ (sử dụng multiprocessing)
    df_anomalies_denorm['suspicious_reason'] = parallel_get_reason(df_anomalies_denorm, df_combined, df_original, numeric_columns)

    # 13. Lưu file CSV readable
    columns_to_save = ['claim_id', 'patient_id', 'provider_id', 'claim_amount', 'status', 'suspicious_reason']
    df_anomalies_denorm[columns_to_save].to_csv("output/suspicious_cases_readable.csv", index=False, encoding="utf-8-sig")
    
    # 14. Thống kê
    print("*********************************************")
    print(" Đã lưu thống kê tại file: suspicious_cases_readable.csv")
    print("*********************************************")
    print("\nTổng số bất thường được phát hiện:")
    print(df_combined['anomaly'].value_counts())
    
    # Evaluate model
    print("*********************************************")
    print("\nModel Evaluation:")
    evaluate_model(model, features_df, df_combined['anomaly'])
    
    # 15. Lưu báo cáo đánh giá vào file
    with open("output/evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write("===== MODEL EVALUATION REPORT =====\n")
        f.write(f"Tổng số mẫu: {len(df_combined)}\n")
        f.write(f"Tổng số bất thường phát hiện: {(df_combined['anomaly'] == -1).sum()}\n")
        f.write(f"Tỷ lệ bất thường: {(df_combined['anomaly'] == -1).mean():.4f}\n\n")

        # Ghi Silhouette Score và Precision@k
        f.write(f"Silhouette Score: {silhouette_score(features_df, df_combined['anomaly']):.4f}\n")
        
        # Precision@k
        k = 100
        anomaly_scores = -model.decision_function(features_df)
        top_k_indices = np.argsort(anomaly_scores)[-k:]
        precision_at_k = sum(df_combined['anomaly'].iloc[top_k_indices] == -1) / k
        f.write(f"Precision@{k}: {precision_at_k:.4f}\n")

        f.write("\n File readable: suspicious_cases_readable.csv đã được tạo.\n")
        f.write("=====================================\n")

    print("\n Đã lưu báo cáo tại: output/evaluation_report.txt")