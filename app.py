import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="CDSS Risiko Penyakit Jantung", page_icon="🫀", layout="wide")

st.title("🫀 Sistem Pendukung Keputusan Klinis (CDSS) Risiko Penyakit Jantung")
st.markdown("**Analisis Penambangan Data Menggunakan Algoritma Decision Tree** | Oleh: **Fatur Lukman (A11.2024.16076)**")
st.divider()

# Load Data & Latih Model Langsung (Bebas Error Perbedaan Versi Pickle)
@st.cache_resource
def load_and_train():
    df_raw = pd.read_csv("heart.csv")
    df_clean = df_raw.drop_duplicates().reset_index(drop=True)
    
    cat_cols = ["cp", "restecg", "slope", "thal"]
    df_encoded = pd.get_dummies(df_clean, columns=cat_cols, drop_first=False)
    
    X = df_encoded.drop("target", axis=1)
    y = df_encoded["target"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_split=5,
        min_samples_leaf=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    return df_raw, df_clean, model, list(X.columns), cat_cols, X_test, y_test, y_pred

df_raw, df_clean, model, model_columns, cat_cols, X_test, y_test, y_pred = load_and_train()

# 4 Tab sesuai Ketentuan UAS
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Proses Bisnis & Dataset",
    "2️⃣ Exploratory Data Analysis (EDA)",
    "3️⃣ Algoritma & Deteksi Fitur",
    "4️⃣ Simulasi Prediksi Pasien",
])

with tab1:
    st.header("1. Proses Bisnis (Masalah & Tujuan)")
    col1, col2 = st.columns(2)
    with col1:
        st.info(
            "**Permasalahan Bisnis:**\n"
            "- Penyakit jantung merupakan penyebab kematian tertinggi.\n"
            "- Diagnosis medis konvensional memakan waktu lama & biaya tes lab mahal.\n"
            "- Data rekam medis pasien menumpuk namun belum dimanfaatkan untuk skrining dini."
        )
    with col2:
        st.success(
            "**Tujuan Proyek:**\n"
            "- Membangun model *Decision Tree* transparan (*white-box*) untuk deteksi dini risiko jantung.\n"
            "- Memprioritaskan sensitivitas (**Recall ≥ 85%**) agar pasien berisiko tidak lolos deteksi (*False Negative* rendah).\n"
            "- Menghasilkan aturan klinis (*If-Then Rules*) yang mudah diverifikasi dokter."
        )

    st.header("2. Dataset & Penjelasan Label")
    st.markdown(
        "- **Sumber:** Kaggle (*Heart Disease Dataset*) / UCI Machine Learning Repository.\n"
        "- **Label `0` (Negatif / Sehat):** Penyempitan pembuluh darah < 50%.\n"
        "- **Label `1` (Positif / Berisiko):** Penyempitan pembuluh darah > 50%."
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Data Mentah Awal", f"{len(df_raw)} Baris")
    m2.metric("Data Duplikat Dihapus", f"{df_raw.duplicated().sum()} Baris")
    m3.metric("Data Pasien Unik", f"{len(df_clean)} Baris")

    st.dataframe(df_clean.head(10))

with tab2:
    st.header("Exploratory Data Analysis (EDA)")
    st.write(f"Total *Missing Values* setelah pembersihan: **{df_clean.isnull().sum().sum()}**")
    st.dataframe(df_clean.describe().T)

    c1, c2 = st.columns([1, 2])
    with c1:
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        sns.countplot(data=df_clean, x="target", hue="target", palette=["#2ecc71", "#e74c3c"], legend=False, ax=ax1)
        ax1.set_xticks([0, 1])
        ax1.set_xticklabels(["0 (Sehat)", "1 (Berisiko)"])
        ax1.set_title("Distribusi Kelas Target (302 Data Unik)")
        st.pyplot(fig1)
    with c2:
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        sns.heatmap(df_clean.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax2)
        ax2.set_title("Correlation Heatmap Antar-Atribut Klinis")
        st.pyplot(fig2)

with tab3:
    st.header("Evaluasi Decision Tree & Deteksi Fitur Dominan")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred)*100:.2f}%")
    c2.metric("Recall", f"{recall_score(y_test, y_pred)*100:.2f}%")
    c3.metric("Precision", f"{precision_score(y_test, y_pred)*100:.2f}%")
    c4.metric("F1-Score", f"{f1_score(y_test, y_pred)*100:.2f}%")

    col_m1, col_m2 = st.columns([1, 1.5])
    with col_m1:
        st.subheader("Confusion Matrix")
        fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Pred: 0", "Pred: 1"], yticklabels=["Aktual: 0", "Aktual: 1"], ax=ax_cm)
        st.pyplot(fig_cm)

    with col_m2:
        st.subheader("Deteksi Fitur Paling Berpengaruh (Feature Importance)")
        importances = pd.Series(model.feature_importances_, index=model_columns).sort_values(ascending=False)
        top_fi = importances[importances > 0]
        fig_fi, ax_fi = plt.subplots(figsize=(6, 4))
        sns.barplot(x=top_fi.values, y=top_fi.index, hue=top_fi.index, palette="viridis", legend=False, ax=ax_fi)
        ax_fi.set_title("Peringkat Fitur Penentu Risiko Penyakit Jantung")
        st.pyplot(fig_fi)

    st.subheader("Visualisasi Pohon Keputusan (Decision Tree)")
    fig_tree, ax_tree = plt.subplots(figsize=(20, 9))
    plot_tree(model, feature_names=model_columns, class_names=["Sehat (0)", "Berisiko (1)"],
              filled=True, rounded=True, fontsize=9, ax=ax_tree)
    st.pyplot(fig_tree)

    with st.expander("Lihat Aturan Keputusan (If-Then Rules)"):
        st.code(export_text(model, feature_names=model_columns), language="text")

with tab4:
    st.header("🩺 Cek Risiko Kesehatan Jantung Anda")
    st.markdown(
        "Isi data diri dan hasil pemeriksaan kesehatan dasar di bawah ini menggunakan bahasa yang sederhana, "
        "lalu tekan tombol **Cek Hasil Prediksi** untuk mengetahui tingkat risiko penyakit jantung."
    )

    with st.form("form_prediksi"):
        col_i1, col_i2, col_i3 = st.columns(3)

        with col_i1:
            age = st.slider(
                "1. Usia Anda Saat Ini (Tahun)", 20, 100, 54,
                help="Geser sesuai usia pasien."
            )
            sex = st.selectbox(
                "2. Jenis Kelamin", [1, 0],
                format_func=lambda x: "Laki-laki" if x == 1 else "Perempuan"
            )
            cp = st.selectbox(
                "3. Keluhan Nyeri Dada yang Dirasakan", [0, 1, 2, 3],
                format_func=lambda x: {
                    0: "Nyeri dada berat terasa menekan (khas gejala jantung)",
                    1: "Nyeri dada ringan / terasa tidak nyaman sesekali",
                    2: "Nyeri dada bukan karena jantung (misal: masuk angin/otot)",
                    3: "Tidak pernah merasakan nyeri dada sama sekali"
                }[x],
                help="Pilih kondisi keluhan di bagian dada yang paling sesuai."
            )
            trestbps = st.slider(
                "4. Tekanan Darah Tensi Atas / Sistolik (mmHg)", 80, 220, 130,
                help="Angka atas saat cek tensi dalam keadaan santai (Normal: sekitar 110–120)."
            )
            chol = st.slider(
                "5. Kadar Kolesterol Total (mg/dl)", 100, 600, 240,
                help="Hasil cek darah kolesterol (Batas normal: di bawah 200 mg/dl)."
            )

        with col_i2:
            fbs = st.selectbox(
                "6. Apakah Gula Darah Puasa Tinggi (> 120 mg/dl)?", [0, 1],
                format_func=lambda x: "Ya, gula darah tinggi (di atas 120)" if x == 1 else "Tidak, gula darah normal (120 ke bawah)",
                help="Hasil cek gula darah setelah puasa minimal 8 jam."
            )
            restecg = st.selectbox(
                "7. Hasil Rekam Jantung (EKG) Saat Istirahat", [0, 1, 2],
                format_func=lambda x: {
                    0: "Normal (tidak ada kelainan)",
                    1: "Ada sedikit gangguan irama/gelombang jantung",
                    2: "Ada tanda pembengkakan otot bilik jantung"
                }[x],
                help="Dilihat dari catatan dokter pada kertas hasil rekam jantung (EKG)."
            )
            thalach = st.slider(
                "8. Detak Jantung Tertinggi Saat Aktivitas (per menit)", 60, 220, 150,
                help="Denyut nadi paling cepat saat berjalan cepat atau berolahraga."
            )
            exang = st.selectbox(
                "9. Apakah Dada Terasa Nyeri Saat Berolahraga/Aktivitas Berat?", [0, 1],
                format_func=lambda x: "Ya, dada terasa nyeri/sesak saat aktivitas" if x == 1 else "Tidak terasa nyeri"
            )

        with col_i3:
            oldpeak = st.slider(
                "10. Tingkat Kelelahan Jantung di Grafik EKG (Skala 0 – 7)", 0.0, 7.0, 1.0, step=0.1,
                help="Angka penurunan grafik rekam jantung setelah berolahraga (0 = sangat baik, makin tinggi makin berat)."
            )
            slope = st.selectbox(
                "11. Pola Grafik Jantung Setelah Puncak Olahraga", [0, 1, 2],
                format_func=lambda x: {
                    0: "Naik (Pemulihan jantung baik)",
                    1: "Datar (Pemulihan jantung sedang)",
                    2: "Menurun (Tanda jantung kurang suplai darah)"
                }[x]
            )
            ca = st.selectbox(
                "12. Jumlah Pembuluh Darah Jantung yang Menyempit", [0, 1, 2, 3],
                format_func=lambda x: "Tidak ada penyempitan (0 pembuluh)" if x == 0 else f"Ada {x} pembuluh darah menyempit",
                help="Hasil pemeriksaan rontgen khusus pembuluh darah jantung (0 sampai 3)."
            )
            thal = st.selectbox(
                "13. Kondisi Aliran Darah ke Otot Jantung", [1, 2, 3],
                format_func=lambda x: {
                    1: "Aliran darah normal dan lancar",
                    2: "Ada gangguan aliran darah permanen (bekas luka jantung)",
                    3: "Aliran darah sempat terhambat saat olahraga, tapi normal saat istirahat"
                }[x],
                help="Hasil tes pemindaian aliran darah jantung."
            )

        submit = st.form_submit_button("🔍 Cek Hasil Prediksi Risiko")

    if submit:
        input_df = pd.DataFrame([{
            "age": age, "sex": sex, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "thalach": thalach, "exang": exang, "oldpeak": oldpeak,
            "ca": ca, "cp": cp, "restecg": restecg, "slope": slope, "thal": thal
        }])
        input_encoded = pd.get_dummies(input_df, columns=cat_cols).reindex(columns=model_columns, fill_value=0)
        pred = model.predict(input_encoded)[0]
        prob = model.predict_proba(input_encoded)[0]

        st.subheader("📋 Kesimpulan Skrining Awal:")
        if pred == 1:
            st.error(
                f"⚠️ **TERDETEKSI BERISIKO PENYAKIT JANTUNG** (Tingkat Keyakinan Sistem: **{prob[1]*100:.1f}%**)\n\n"
                "**Apa artinya ini?** Berdasarkan pola data medis Anda, sistem mendeteksi adanya tanda-tanda penyempitan pembuluh darah jantung. "
                "Segera konsultasikan hasil ini ke dokter atau fasilitas kesehatan terdekat untuk pemeriksaan lebih lanjut."
            )
        else:
            st.success(
                f"✅ **KONDISI JANTUNG CENDERUNG AMAN / TIDAK BERISIKO** (Tingkat Keyakinan Sistem: **{prob[0]*100:.1f}%**)\n\n"
                "**Apa artinya ini?** Berdasarkan data yang dimasukkan, kondisi jantung Anda berada dalam kategori aman. "
                "Tetap jaga pola makan sehat, rutin berolahraga, dan lakukan cek kesehatan berkala."
            )
        st.caption("Catatan: Hasil ini merupakan alat bantu deteksi dini berbasis data (Decision Tree) sesuai tujuan penelitian, bukan pengganti diagnosis resmi dokter.")
