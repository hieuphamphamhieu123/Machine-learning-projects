"""
Vietnamese Social Media Sentiment Analysis — Streamlit dashboard.
4-page app: single analysis, batch analysis, model comparison, data exploration.
"""

import io
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Allow importing from project root
_PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Phân tích cảm xúc MXH",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LABEL_VI = {0: "Tích cực", 1: "Tiêu cực", 2: "Trung lập"}
LABEL_ICON = {"Tích cực": "🟢", "Tiêu cực": "🔴", "Trung lập": "🟡"}
LABEL_COLOR = {"Tích cực": "#4CAF50", "Tiêu cực": "#F44336", "Trung lập": "#FFC107"}
RESULTS_DIR = _PROJECT_ROOT / "results"
CM_DIR = RESULTS_DIR / "confusion_matrices"
CHARTS_DIR = RESULTS_DIR / "charts"
MODEL_KEYS = {"Naive Bayes": "nb", "SVM": "svm", "BiLSTM": "bilstm"}
MODEL_FILES = {
    "nb": RESULTS_DIR / "naive_bayes.pkl",
    "svm": RESULTS_DIR / "svm_model.pkl",
    "bilstm": RESULTS_DIR / "bilstm_trainer.pkl",
}


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Đang tải bộ tiền xử lý…")
def get_processor():
    """Load and cache the text preprocessing pipeline."""
    from src.preprocess import SocialMediaTextProcessor
    return SocialMediaTextProcessor()


@st.cache_resource(show_spinner="Đang tải bộ trích xuất đặc trưng…")
def get_extractor():
    """Load and cache TF-IDF and Word2Vec feature extractor."""
    from src.feature_extraction import FeatureExtractor
    ext = FeatureExtractor()
    tfidf_path = RESULTS_DIR / "tfidf_vectorizer.pkl"
    w2v_path = RESULTS_DIR / "word2vec.model"
    if tfidf_path.exists():
        ext.load_tfidf()
    if w2v_path.exists():
        ext.load_word2vec()
    return ext


@st.cache_resource(show_spinner="Đang tải mô hình…")
def get_model(model_key: str):
    """Load a trained classifier by key.

    Args:
        model_key: One of "nb", "svm", "bilstm".

    Returns:
        Loaded classifier object or None if unavailable.
    """
    try:
        if model_key == "nb":
            from src.models.naive_bayes import NaiveBayesClassifier
            return NaiveBayesClassifier.load()
        elif model_key == "svm":
            from src.models.svm_model import SVMClassifier
            return SVMClassifier.load()
        elif model_key == "bilstm":
            from src.models.bilstm_model import BiLSTMTrainer
            return BiLSTMTrainer.load()
    except FileNotFoundError:
        return None


@st.cache_data
def load_comparison_csv() -> Optional[pd.DataFrame]:
    """Load model comparison results CSV."""
    path = RESULTS_DIR / "comparison.csv"
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


@st.cache_data
def load_processed_data() -> Optional[pd.DataFrame]:
    """Load the processed dataset for exploration."""
    path = _PROJECT_ROOT / "data" / "processed" / "processed_data.csv"
    if path.exists():
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def predict_single(text: str, model_key: str):
    """Run inference on a single text.

    Args:
        text: Raw social media text.
        model_key: Model identifier.

    Returns:
        Tuple (cleaned_text, label_str, proba_array, elapsed_ms).
    """
    processor = get_processor()
    extractor = get_extractor()
    model = get_model(model_key)

    if model is None:
        return None, None, None, None

    t0 = time.time()
    cleaned = processor.process(text)

    if model_key in ("nb", "svm"):
        X = extractor.transform_tfidf(pd.Series([cleaned]))
        y_pred = model.predict(X)[0]
        y_proba = model.predict_proba(X)[0]
    else:
        y_pred_arr = model.predict([cleaned])
        y_proba = model.predict_proba([cleaned])[0]
        y_pred = int(y_pred_arr[0])

    label = LABEL_VI.get(int(y_pred), "Trung lập")
    elapsed_ms = (time.time() - t0) * 1000
    return cleaned, label, y_proba, elapsed_ms


def predict_batch(texts: list, model_key: str):
    """Run inference on a batch of texts.

    Args:
        texts: List of raw text strings.
        model_key: Model identifier.

    Returns:
        Tuple (labels_list, proba_matrix).
    """
    processor = get_processor()
    extractor = get_extractor()
    model = get_model(model_key)

    if model is None:
        return None, None

    cleaned = [processor.process(t) for t in texts]

    if model_key in ("nb", "svm"):
        X = extractor.transform_tfidf(pd.Series(cleaned))
        preds = model.predict(X)
        probas = model.predict_proba(X)
    else:
        preds = model.predict(cleaned)
        probas = model.predict_proba(cleaned)

    labels = [LABEL_VI.get(int(p), "Trung lập") for p in preds]
    return labels, probas


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(selected_model_key: str) -> None:
    """Render the persistent sidebar with system info.

    Args:
        selected_model_key: Currently selected model key.
    """
    with st.sidebar:
        st.markdown("## 💬 Phân tích Cảm xúc MXH")
        st.markdown("*Vietnamese Social Media Sentiment*")
        st.divider()

        st.markdown("### 📊 Thông tin mô hình")
        comp_df = load_comparison_csv()
        if comp_df is not None:
            model_display = {"nb": "Naive Bayes", "svm": "SVM", "bilstm": "BiLSTM"}
            display_name = model_display.get(selected_model_key, selected_model_key)
            row = comp_df[comp_df["Model"] == display_name]
            if not row.empty:
                st.metric("Accuracy", f"{row.iloc[0]['Accuracy']:.1%}")
                st.metric("F1 Macro", f"{row.iloc[0]['F1_macro']:.4f}")
            else:
                st.info("Chưa có kết quả đánh giá.")
        else:
            st.info("Chưa có kết quả đánh giá.\nChạy `python src/train.py --models all` để huấn luyện.")

        st.divider()
        st.markdown("### 🔢 Phiên làm việc")
        if "total_analyzed" not in st.session_state:
            st.session_state.total_analyzed = 0
        st.metric("Bình luận đã phân tích", st.session_state.total_analyzed)

        st.divider()
        st.markdown("### ℹ️ Về hệ thống")
        st.markdown(
            "Hệ thống phân tích cảm xúc người dùng mạng xã hội Việt Nam.\n\n"
            "**Nền tảng:** Facebook · Shopee · YouTube\n\n"
            "**Nhãn:** Tích cực · Tiêu cực · Trung lập"
        )


# ---------------------------------------------------------------------------
# Page 1 — Single analysis
# ---------------------------------------------------------------------------

def page_single_analysis() -> None:
    """Render the single-comment sentiment analysis page."""
    st.header("🔍 Phân tích cảm xúc đơn lẻ")
    st.markdown("Nhập bình luận từ mạng xã hội để phân tích cảm xúc.")

    col1, col2 = st.columns([3, 1])
    with col1:
        text_input = st.text_area(
            "Nhập bình luận mạng xã hội...",
            height=140,
            placeholder="Ví dụ: Sản phẩm xịn vcl 😍 ship nhanh, đóng gói cẩn thận, sẽ ủng hộ shop dài dài!",
        )
    with col2:
        platform = st.selectbox("Nền tảng", ["Facebook", "Shopee", "YouTube"])
        model_name = st.selectbox("Mô hình", list(MODEL_KEYS.keys()))
        analyze_btn = st.button("🚀 Phân tích ngay", use_container_width=True, type="primary")

    if analyze_btn and text_input.strip():
        model_key = MODEL_KEYS[model_name]
        with st.spinner("Đang phân tích…"):
            cleaned, label, proba, elapsed_ms = predict_single(text_input, model_key)

        if label is None:
            st.error(
                f"Mô hình **{model_name}** chưa được huấn luyện.\n\n"
                "Chạy: `python src/train.py --models all`"
            )
            return

        st.session_state.total_analyzed += 1

        st.divider()
        # --- Result label ---
        icon = LABEL_ICON.get(label, "🟡")
        color = LABEL_COLOR.get(label, "#FFC107")
        st.markdown(
            f"""
            <div style='text-align:center; padding:20px; border-radius:12px;
                        background-color:{color}22; border:2px solid {color};'>
                <h1 style='color:{color}; margin:0;'>{icon} {label.upper()}</h1>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"⏱️ Thời gian xử lý: {elapsed_ms:.1f} ms  •  🖥️ Nền tảng: {platform}")

        st.divider()

        # --- Probability bars ---
        st.markdown("#### 📊 Xác suất từng nhãn")
        labels_vi = ["Tích cực", "Tiêu cực", "Trung lập"]
        colors_list = ["#4CAF50", "#F44336", "#FFC107"]
        if proba is not None and len(proba) == 3:
            for lbl, prob, clr in zip(labels_vi, proba, colors_list):
                st.markdown(f"**{LABEL_ICON[lbl]} {lbl}**")
                st.progress(float(prob), text=f"{prob:.1%}")

        # --- Before / After preprocessing ---
        st.divider()
        st.markdown("#### 🔄 Tiền xử lý văn bản")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Văn bản gốc**")
            st.code(text_input, language=None)
        with col_b:
            st.markdown("**Sau tiền xử lý**")
            st.code(cleaned or "(rỗng)", language=None)

    elif analyze_btn:
        st.warning("Vui lòng nhập bình luận trước khi phân tích.")


# ---------------------------------------------------------------------------
# Page 2 — Batch analysis
# ---------------------------------------------------------------------------

def page_batch_analysis() -> None:
    """Render the batch CSV upload and analysis page."""
    st.header("📂 Phân tích hàng loạt")
    st.markdown(
        "Upload file CSV với cột **`text`** (bắt buộc), "
        "cột `platform` và `timestamp` (tùy chọn)."
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded = st.file_uploader("Chọn file CSV", type=["csv"])
    with col2:
        batch_model = st.selectbox("Mô hình phân tích", list(MODEL_KEYS.keys()), key="batch_model")
        run_batch = st.button("⚡ Phân tích tất cả", type="primary", use_container_width=True)

    if uploaded is None:
        st.info("Chưa có file được tải lên. Vui lòng chọn file CSV.")
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Không thể đọc file CSV: {e}")
        return

    if "text" not in df.columns:
        st.error("File CSV phải có cột **`text`**.")
        return

    st.success(f"Đã tải {len(df):,} bình luận.")
    st.dataframe(df.head(5), use_container_width=True)

    if not run_batch:
        return

    model_key = MODEL_KEYS[batch_model]
    with st.spinner(f"Đang phân tích {len(df):,} bình luận với {batch_model}…"):
        labels, probas = predict_batch(df["text"].fillna("").tolist(), model_key)

    if labels is None:
        st.error(
            f"Mô hình **{batch_model}** chưa được huấn luyện.\n\n"
            "Chạy: `python src/train.py --models all`"
        )
        return

    st.session_state.total_analyzed += len(df)

    result_df = df.copy()
    result_df["sentiment"] = labels
    if probas is not None:
        result_df["confidence"] = [float(p.max()) for p in probas]

    st.divider()
    st.markdown("### 📋 Kết quả phân tích")
    display_cols = ["text", "sentiment", "confidence"] + (
        ["platform"] if "platform" in result_df.columns else []
    ) + (["timestamp"] if "timestamp" in result_df.columns else [])
    st.dataframe(
        result_df[[c for c in display_cols if c in result_df.columns]],
        use_container_width=True,
        height=300,
    )

    # --- Pie chart ---
    st.markdown("### 🥧 Tỷ lệ cảm xúc")
    counts = result_df["sentiment"].value_counts().reset_index()
    counts.columns = ["Nhãn", "Số lượng"]
    fig_pie = px.pie(
        counts,
        values="Số lượng",
        names="Nhãn",
        color="Nhãn",
        color_discrete_map=LABEL_COLOR,
        title="Phân phối cảm xúc",
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # --- Timeline if timestamp exists ---
    if "timestamp" in result_df.columns:
        try:
            result_df["timestamp"] = pd.to_datetime(result_df["timestamp"], errors="coerce")
            ts_df = result_df.dropna(subset=["timestamp"]).copy()
            ts_df["date"] = ts_df["timestamp"].dt.date
            trend = (
                ts_df.groupby(["date", "sentiment"]).size().reset_index(name="count")
            )
            fig_line = px.line(
                trend,
                x="date",
                y="count",
                color="sentiment",
                color_discrete_map=LABEL_COLOR,
                title="Xu hướng cảm xúc theo thời gian",
                labels={"date": "Ngày", "count": "Số lượng", "sentiment": "Cảm xúc"},
            )
            st.markdown("### 📈 Xu hướng theo thời gian")
            st.plotly_chart(fig_line, use_container_width=True)
        except Exception as e:
            logger.warning("Timeline chart failed: %s", e)

    # --- Platform comparison if platform exists ---
    if "platform" in result_df.columns:
        platform_counts = (
            result_df.groupby(["platform", "sentiment"]).size().reset_index(name="count")
        )
        fig_bar = px.bar(
            platform_counts,
            x="platform",
            y="count",
            color="sentiment",
            barmode="group",
            color_discrete_map=LABEL_COLOR,
            title="Cảm xúc theo nền tảng",
            labels={"platform": "Nền tảng", "count": "Số lượng", "sentiment": "Cảm xúc"},
        )
        st.markdown("### 📊 So sánh theo nền tảng")
        st.plotly_chart(fig_bar, use_container_width=True)

    # --- Download ---
    st.divider()
    csv_bytes = result_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="⬇️ Tải xuống kết quả CSV",
        data=csv_bytes,
        file_name="sentiment_results.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Page 3 — Model comparison
# ---------------------------------------------------------------------------

def page_model_comparison() -> None:
    """Render the model comparison page with metrics and confusion matrices."""
    st.header("⚖️ So sánh mô hình")

    comp_df = load_comparison_csv()
    if comp_df is None:
        st.warning(
            "Chưa có kết quả so sánh.\n\n"
            "Chạy `python src/train.py --models all` để tạo kết quả."
        )
        return

    st.markdown("### 📊 Bảng so sánh chi tiết")
    st.dataframe(
        comp_df.style.highlight_max(
            subset=[c for c in ["Accuracy", "F1_macro", "F1_weighted", "MCC"] if c in comp_df.columns],
            color="#d4edda",
        ),
        use_container_width=True,
    )

    # --- F1 comparison bar chart ---
    if {"Model", "F1_macro", "F1_weighted"}.issubset(comp_df.columns):
        st.markdown("### 📈 Biểu đồ so sánh F1")
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="F1 Macro",
            x=comp_df["Model"],
            y=comp_df["F1_macro"],
            marker_color="#2196F3",
            text=comp_df["F1_macro"].round(4),
            textposition="outside",
        ))
        fig.add_trace(go.Bar(
            name="F1 Weighted",
            x=comp_df["Model"],
            y=comp_df["F1_weighted"],
            marker_color="#FF9800",
            text=comp_df["F1_weighted"].round(4),
            textposition="outside",
        ))
        fig.update_layout(
            barmode="group",
            yaxis=dict(range=[0, 1.1], title="F1 Score"),
            xaxis_title="Mô hình",
            title="So sánh F1 Macro và F1 Weighted",
            legend_title="Chỉ số",
        )
        st.plotly_chart(fig, use_container_width=True)

    # --- Confusion matrices side by side ---
    st.markdown("### 🔢 Ma trận nhầm lẫn")
    cm_files = {
        "Naive Bayes": CM_DIR / "naive_bayes_cm.png",
        "SVM": CM_DIR / "svm_cm.png",
        "BiLSTM": CM_DIR / "bilstm_cm.png",
    }
    cols = st.columns(3)
    for col, (name, path) in zip(cols, cm_files.items()):
        with col:
            st.markdown(f"**{name}**")
            if path.exists():
                st.image(str(path), use_container_width=True)
            else:
                st.info(f"Chưa có ảnh cho {name}")

    # --- Best model recommendation ---
    st.divider()
    st.markdown("### 🏆 Phân tích & Khuyến nghị")
    if "F1_macro" in comp_df.columns:
        best_idx = comp_df["F1_macro"].idxmax()
        best_model = comp_df.loc[best_idx, "Model"]
        best_f1 = comp_df.loc[best_idx, "F1_macro"]
        st.success(
            f"**{best_model}** đạt F1 Macro cao nhất ({best_f1:.4f}), "
            "phù hợp nhất cho phân tích cảm xúc mạng xã hội tiếng Việt.\n\n"
            "- **Naive Bayes**: Huấn luyện nhanh, phù hợp với dữ liệu hạn chế.\n"
            "- **SVM**: Cân bằng tốt giữa tốc độ và độ chính xác với TF-IDF.\n"
            "- **BiLSTM**: Hiểu ngữ cảnh tốt hơn nhờ self-attention, phù hợp dữ liệu lớn."
        )


# ---------------------------------------------------------------------------
# Page 4 — Data exploration
# ---------------------------------------------------------------------------

def page_data_exploration() -> None:
    """Render the dataset exploration and word cloud page."""
    st.header("🔬 Khám phá dữ liệu")

    df = load_processed_data()
    if df is None:
        st.warning(
            "Chưa có dữ liệu đã xử lý.\n\n"
            "Chạy `python src/train.py --models all` để tạo dữ liệu."
        )
        return

    st.markdown(f"**Tổng số mẫu:** {len(df):,}")

    # --- Label distribution ---
    if "label" in df.columns:
        st.markdown("### 📊 Phân phối nhãn")
        counts = df["label"].value_counts().reset_index()
        counts.columns = ["Nhãn", "Số lượng"]
        fig_bar = px.bar(
            counts,
            x="Nhãn",
            y="Số lượng",
            color="Nhãn",
            color_discrete_map=LABEL_COLOR,
            title="Số lượng mẫu theo nhãn cảm xúc",
            text="Số lượng",
        )
        fig_bar.update_traces(textposition="outside")
        st.plotly_chart(fig_bar, use_container_width=True)

    # --- Text length distribution ---
    if "token_count" in df.columns:
        st.markdown("### 📏 Phân phối độ dài văn bản")
        fig_hist = px.histogram(
            df,
            x="token_count",
            nbins=40,
            color_discrete_sequence=["#2196F3"],
            title="Phân phối số từ sau tiền xử lý",
            labels={"token_count": "Số từ", "count": "Số lượng"},
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # --- Top 20 words per class ---
    if "cleaned_text" in df.columns and "label" in df.columns:
        st.markdown("### 🔤 Top 20 từ xuất hiện nhiều nhất theo nhãn")
        label_tabs = st.tabs(list(LABEL_ICON.keys()))
        for tab, label_vi in zip(label_tabs, LABEL_ICON.keys()):
            with tab:
                subset = df[df["label"] == label_vi]["cleaned_text"].dropna()
                if subset.empty:
                    st.info(f"Không có dữ liệu cho nhãn {label_vi}.")
                    continue
                all_words = " ".join(subset.astype(str)).split()
                from collections import Counter
                word_freq = Counter(all_words).most_common(20)
                if word_freq:
                    words_df = pd.DataFrame(word_freq, columns=["Từ", "Số lần"])
                    fig_word = px.bar(
                        words_df,
                        x="Số lần",
                        y="Từ",
                        orientation="h",
                        color_discrete_sequence=[LABEL_COLOR.get(label_vi, "#2196F3")],
                        title=f"Top 20 từ — {LABEL_ICON[label_vi]} {label_vi}",
                    )
                    fig_word.update_layout(yaxis=dict(categoryorder="total ascending"))
                    st.plotly_chart(fig_word, use_container_width=True)

    # --- Word clouds ---
    st.markdown("### ☁️ Word Cloud theo cảm xúc")
    wc_files = {
        "Tích cực": CHARTS_DIR / "wordcloud_positive.png",
        "Tiêu cực": CHARTS_DIR / "wordcloud_negative.png",
        "Trung lập": CHARTS_DIR / "wordcloud_neutral.png",
    }
    wc_cols = st.columns(3)
    for col, (label_vi, path) in zip(wc_cols, wc_files.items()):
        with col:
            st.markdown(f"**{LABEL_ICON[label_vi]} {label_vi}**")
            if path.exists():
                st.image(str(path), use_container_width=True)
            else:
                st.info(f"Chưa có word cloud cho {label_vi}")


# ---------------------------------------------------------------------------
# Main router
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point — renders sidebar navigation and routes to the selected page."""
    pages = {
        "🔍 Phân tích cảm xúc": page_single_analysis,
        "📂 Phân tích hàng loạt": page_batch_analysis,
        "⚖️ So sánh mô hình": page_model_comparison,
        "🔬 Khám phá dữ liệu": page_data_exploration,
    }

    with st.sidebar:
        selected_page = st.radio("Điều hướng", list(pages.keys()), label_visibility="collapsed")

    # Determine current model for sidebar metrics display
    if "model_selection" not in st.session_state:
        st.session_state.model_selection = "nb"

    render_sidebar(st.session_state.model_selection)

    pages[selected_page]()


if __name__ == "__main__":
    main()
