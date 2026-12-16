"""Demo phân loại cảm xúc phản hồi sinh viên. Chạy: streamlit run app/streamlit_app.py"""
import json
from pathlib import Path

import streamlit as st

from sentiment.neutral import classify

from sentiment.preprocess.normalize import Normalizer
from sentiment.predict import load_model, predict_texts
from sentiment.preprocess.clean import clean_text
from sentiment.preprocess.segment import prepare_model_texts
from sentiment.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    0: ("Tiêu cực", "😞", "#e5484d"),
    1: ("Trung tính", "😐", "#f5a524"),
    2: ("Tích cực", "😊", "#30a46c"),
}
EXAMPLES = {
    "Không dấu": "gv day ko hieu j",
    "👍 Lời khen": "giảng viên dạy rất nhiệt tình và dễ hiểu .",
    "🏫 Phòng học": "phòng học nóng , máy chiếu thường xuyên bị hỏng .",
    "📋 Mô tả": "môn học có ba tín chỉ , học vào buổi sáng .",
    "🚫 Phủ định": "thầy không bao giờ trả lời email của sinh viên .",
    "⚖️ Tương phản": "slide hơi sơ sài nhưng thầy giảng rất kỹ .",
}
# Chữ có dấu tiếng Việt; câu không có ký tự nào trong đây coi như gõ không dấu.
ACCENTED = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")


# Cấu hình được chọn theo Macro-F1 dev cho mỗi họ mô hình.
MODELS = {
    "TF-IDF + Logistic Regression": (
        ROOT / "experiments/tfidf_lr_20261209T104747_677519Z/config.yaml",
        ROOT / "experiments/tfidf_lr_20261209T104747_677519Z/checkpoint",
    ),
    "BiLSTM + fastText": (
        ROOT / "experiments/bilstm_no_segment/config.yaml",
        ROOT / "experiments/bilstm_no_segment/checkpoint",
    ),
    "PhoBERT-base": (
        ROOT / "experiments/phobert_20261209T133148_913053Z/config.yaml",
        ROOT / "experiments/phobert_20261209T133148_913053Z/checkpoint",
    ),
}


# Bản cục bộ có thể lưu theo thời điểm chạy thay vì bí danh.
if not MODELS["BiLSTM + fastText"][1].exists():
    run = ROOT / "experiments/bilstm_20261209T142815_083471Z"
    MODELS["BiLSTM + fastText"] = (run / "config.yaml", run / "checkpoint")


@st.cache_resource(show_spinner="Đang tạo từ điển từ tập train…")
def get_normalizer():
    return Normalizer.from_train(
        ROOT / "data/processed/train.csv", **load_config(ROOT / "configs/normalization.yaml")
    )


@st.cache_resource(show_spinner="Đang nạp mô hình…")
def get_model(name: str):
    config_path, checkpoint = MODELS[name]
    config = load_config(config_path, base_path=ROOT / "configs/base.yaml")
    return load_model(config["model_name"], checkpoint), config


def available_models() -> list[str]:
    return [name for name, (cfg, ckpt) in MODELS.items() if cfg.exists() and ckpt.exists()]


def prob_bar(label_id: int, value: float, highlight: bool) -> str:
    name, emoji, color = LABELS[label_id]
    weight = "700" if highlight else "400"
    return f"""
    <div style="display:flex;align-items:center;gap:.6rem;margin:.25rem 0;">
      <div style="width:7.5rem;font-weight:{weight}">{emoji} {name}</div>
      <div style="flex:1;background:rgba(128,128,128,.18);border-radius:999px;height:.8rem;overflow:hidden">
        <div style="width:{value * 100:.1f}%;background:{color};height:100%;border-radius:999px"></div>
      </div>
      <div style="width:3.6rem;text-align:right;font-variant-numeric:tabular-nums;font-weight:{weight}">{value:.1%}</div>
    </div>"""


def result_card(model_name: str, prediction) -> None:
    label = prediction["label"]
    name, emoji, color = LABELS[label]
    bars = "".join(prob_bar(i, prediction["probabilities"][i], i == label) for i in (0, 1, 2))
    st.markdown(
        f"""
        <div style="border:1px solid rgba(128,128,128,.25);border-left:6px solid {color};
                    border-radius:12px;padding:1rem 1.2rem;margin-bottom:1rem">
          <div style="font-size:.85rem;opacity:.7">{model_name}</div>
          <div style="font-size:1.6rem;font-weight:700;color:{color};margin:.2rem 0 .6rem">
            {emoji} {name} <span style="font-size:1rem;opacity:.75">· {prediction['confidence']:.1%}</span>
          </div>
          {bars}
        </div>""",
        unsafe_allow_html=True,
    )


def main() -> None:
    """Dựng giao diện nhập bình luận và hiển thị xác suất cảm xúc."""
    st.set_page_config(page_title="Cảm xúc phản hồi sinh viên", page_icon="💬", layout="centered")
    st.title("💬 Cảm xúc phản hồi sinh viên")
    st.caption(
        "Nhập một câu nhận xét về môn học hoặc giảng viên. Mô hình huấn luyện trên UIT-VSFC "
        "và trả về nhãn cùng xác suất cho ba lớp: tiêu cực, trung tính, tích cực."
    )

    models = available_models()
    if not models:
        st.error("Chưa tìm thấy checkpoint nào trong `experiments/`. Xem README để huấn luyện hoặc tải checkpoint.")
        return

    with st.sidebar:
        st.header("⚙️ Tùy chọn")
        compare = st.toggle("So sánh tất cả mô hình", value=len(models) > 1)
        chosen = models if compare else [st.radio("Mô hình", models, index=len(models) - 1)]
        lowercase = st.checkbox(
            "Chuyển về chữ thường", value=True,
            help="Câu trong UIT-VSFC đều viết thường, nên viết thường giúp mô hình đoán sát hơn.",
        )
        normalize_input = st.toggle("Chuẩn hóa teencode, ký tự lặp và dấu", value=False)
        tune_neutral = st.toggle(
            "Ưu tiên nhận diện trung tính", value=False,
            help="Hệ số chọn trên dev sạch chỉ ảnh hưởng quyết định. Ba xác suất vẫn giữ nguyên.",
        )
        missing = [name for name in MODELS if name not in models]
        if missing:
            st.info("Chưa có checkpoint: " + ", ".join(missing))

    if "text" not in st.session_state:
        st.session_state.text = next(iter(EXAMPLES.values()))
    st.write("**Thử nhanh một ví dụ:**")
    columns = st.columns(len(EXAMPLES))
    for column, (title, example) in zip(columns, EXAMPLES.items()):
        if column.button(title, help=example, use_container_width=True):
            st.session_state.text = example

    text = st.text_area("Câu nhận xét", key="text", height=110, placeholder="vd. thầy dạy dễ hiểu")
    if not st.button("🔍 Phân tích", type="primary", use_container_width=True):
        return
    cleaned = clean_text(text, lowercase=lowercase)
    if not cleaned:
        st.warning("Hãy nhập một câu trước khi phân tích.")
        return
    prepared = cleaned
    if normalize_input:
        try:
            prepared = get_normalizer()(cleaned)
        except (OSError, ValueError) as exc:
            st.error(f"Không thể tạo từ điển từ train. {exc}")
            return
        st.write("Câu sau chuẩn hóa")
        st.code(prepared, language=None)
        st.caption("Kiểm tra lại từ đa nghĩa vì quy tắc có thể khôi phục sai dấu.")
    elif len(cleaned.split()) >= 3 and not ACCENTED & set(cleaned.lower()):
        st.warning("Câu có vẻ không dấu. Bạn có thể bật chuẩn hóa rồi phân tích lại.")

    settings = json.loads((ROOT / "configs/neutral.json").read_text(encoding="utf-8"))
    scores = {}

    def display(name, run, probabilities):
        weight = settings["weights"].get(run, 1.0) if tune_neutral else 1.0
        prediction = classify(probabilities, weight)
        result_card(name, prediction)
        if tune_neutral:
            original = classify(probabilities)["label"]
            st.caption(f"Hệ số trung tính ×{weight:g} · Nhãn gốc {LABELS[original][0]} · "
                       "Hiển thị xác suất trước khi nhân hệ số.")

    for name in chosen:
        model, config = get_model(name)
        with st.spinner(f"{name} đang dự đoán…"):
            prediction = predict_texts(model, [prepared], labels=(0, 1, 2), use_segment=config["use_segment"])[0]
        run = MODELS[name][1].parent.name
        scores[run] = prediction["probabilities"]
        display(name, run, scores[run])

    members = settings["ensemble_members"]
    if compare and all(k in scores for k in members):
        mean = {i: sum(scores[k][i] for k in members) / len(members) for i in LABELS}
        display("Trung bình ba mô hình", "mean_selected_three", mean)

    with st.expander("Văn bản sau tiền xử lý"):
        st.write("Sau làm sạch (NFC, gộp khoảng trắng):")
        st.code(cleaned, language=None)
        st.write("Sau tách từ underthesea (dùng cho mô hình có `use_segment: true`):")
        st.code(prepare_model_texts([prepared], use_segment=True)[0], language=None)


if __name__ == "__main__":
    main()
