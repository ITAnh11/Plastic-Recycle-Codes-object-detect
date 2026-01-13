import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import os

# --- CẤU HÌNH ---
MODEL_PATH = "runs/run_2026-01-12_21-48-42/weights/best.pt"

# --- TỪ ĐIỂN THÔNG TIN CHI TIẾT ---
PLASTIC_INFO = {
    "1": {
        "name": "PET (Polyethylene Terephthalate)",
        "desc": "Chai nước ngọt, nước suối, chai dầu ăn.",
        "safety": "An toàn dùng 1 lần, KHÔNG tái sử dụng lâu dài.",
        "heat_resistance": "Kém (~60°C)",
        "recyclable": True,
        "recycle_level": "Rất dễ tái chế",
        "notes": "Có thể thôi nhiễm chất nếu gặp nhiệt cao.",
    },
    "2": {
        "name": "HDPE (High-Density Polyethylene)",
        "desc": "Bình sữa, chai chất tẩy rửa, dầu gội.",
        "safety": "Rất an toàn, ít thôi nhiễm.",
        "heat_resistance": "Tốt (~110°C)",
        "recyclable": True,
        "recycle_level": "Dễ tái chế",
        "notes": "Bền, chịu lực tốt.",
    },
    "3": {
        "name": "PVC (Polyvinyl Chloride)",
        "desc": "Ống nhựa, màng bọc thực phẩm cũ.",
        "safety": "KHÔNG an toàn cho thực phẩm nóng.",
        "heat_resistance": "Kém",
        "recyclable": False,
        "recycle_level": "Rất khó tái chế",
        "notes": "Có thể chứa chì, phthalates.",
    },
    "4": {
        "name": "LDPE (Low-Density Polyethylene)",
        "desc": "Túi nilon, màng bọc thực phẩm.",
        "safety": "An toàn với thực phẩm nguội.",
        "heat_resistance": "Trung bình (~80°C)",
        "recyclable": True,
        "recycle_level": "Khó tái chế",
        "notes": "Mềm, dẻo.",
    },
    "5": {
        "name": "PP (Polypropylene)",
        "desc": "Hộp thức ăn, hộp sữa chua.",
        "safety": "An toàn nhất cho thực phẩm.",
        "heat_resistance": "Rất tốt (~130°C)",
        "recyclable": True,
        "recycle_level": "Tái chế được",
        "notes": "Dùng được trong lò vi sóng.",
    },
    "6": {
        "name": "PS (Polystyrene)",
        "desc": "Hộp xốp, ly nhựa dùng 1 lần.",
        "safety": "KHÔNG an toàn với đồ nóng.",
        "heat_resistance": "Kém",
        "recyclable": False,
        "recycle_level": "Rất khó tái chế",
        "notes": "Có thể sinh styrene gây hại.",
    },
    "7": {
        "name": "OTHER (PC, ABS, Nylon, ...)",
        "desc": "Bình nước cứng, linh kiện điện tử.",
        "safety": "Cần cẩn trọng (có thể chứa BPA).",
        "heat_resistance": "Tốt",
        "recyclable": False,
        "recycle_level": "Hầu như không tái chế",
        "notes": "Bao gồm nhiều loại nhựa khác nhau.",
    },
    "PLA": {
        "name": "PLA (Polylactic Acid)",
        "desc": "Ống hút sinh học, hộp dùng 1 lần.",
        "safety": "An toàn, thân thiện môi trường.",
        "heat_resistance": "Rất kém (~50°C)",
        "recyclable": False,
        "recycle_level": "Chỉ phân hủy công nghiệp",
        "notes": "Không phân hủy nhanh trong tự nhiên.",
    },
    "unknown": {
        "name": "KHÔNG XÁC ĐỊNH",
        "desc": "Không thể nhận diện rõ loại nhựa này.",
        "safety": "Cảnh báo: Không nên sử dụng.",
        "heat_resistance": "Không rõ",
        "recyclable": False,
        "recycle_level": "Không rõ",
        "notes": "Hình ảnh quá mờ hoặc mã không chuẩn.",
    },
}


# --- HÀM XỬ LÝ CHUỖI LABEL ---
def get_plastic_info(raw_label):
    raw_label = str(raw_label).strip()
    # 1. Thử cắt chuỗi
    parts = raw_label.split("-")
    if len(parts) > 0:
        key = parts[0].strip()
        if key in PLASTIC_INFO:
            return PLASTIC_INFO[key]
    # 2. Thử dùng nguyên chuỗi
    key_upper = raw_label.upper()
    if key_upper in PLASTIC_INFO:
        return PLASTIC_INFO[key_upper]
    return None


# --- HÀM LOAD MODEL ---
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Không tìm thấy file model tại: {MODEL_PATH}")
        st.stop()
    return YOLO(MODEL_PATH)


# --- GIAO DIỆN CHÍNH ---
st.set_page_config(page_title="Nhận diện Nhựa", page_icon="♻️", layout="wide")

st.markdown(
    """
<style>
    .big-font { font-size:20px !important; }
    .stAlert { padding: 10px; border-radius: 10px; }
</style>
""",
    unsafe_allow_html=True,
)

st.title("♻️ AI Phân loại & Tư vấn Nhựa Tái Chế")
st.write("Tải lên hình ảnh mã tái chế để xem thông tin chi tiết.")

# --- SIDEBAR (THANH BÊN) ---
with st.sidebar:
    st.header("⚙️ Cấu hình")

    # 1. Thanh trượt Độ nhạy
    conf_threshold = st.slider("Độ nhạy (Confidence)", 0.0, 1.0, 0.15, 0.05)
    st.caption("Giảm xuống 0.10 - 0.15 nếu ảnh mờ.")

    st.divider()

    # 2. THANH TRƯỢT KÍCH THƯỚC ẢNH (MỚI THÊM)
    st.header("🖼️ Hiển thị")
    display_width = st.slider(
        "Kích thước ảnh (pixel)", min_value=200, max_value=800, value=350, step=50
    )

    st.divider()
    st.write("© 2026 Plastic AI Project")

# Load model
try:
    model = load_model()
except Exception as e:
    st.error(f"Lỗi khởi động model: {e}")
    st.stop()

# --- MAIN LAYOUT ---
col_upload, col_result = st.columns([1, 1])

with col_upload:
    st.subheader("1️⃣ Tải ảnh lên")
    uploaded_file = st.file_uploader(
        "Chọn ảnh (JPG, PNG)...", type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        # Sử dụng biến display_width từ sidebar
        st.image(image, caption="Ảnh gốc", width=display_width)

with col_result:
    st.subheader("2️⃣ Kết quả phân tích")

    if uploaded_file and st.button(
        "🔍 PHÂN TÍCH NGAY", type="primary", use_container_width=True
    ):
        with st.spinner("AI đang đọc mã nhựa..."):
            img_array = np.array(image)
            results = model.predict(img_array, conf=conf_threshold)
            result = results[0]

            # Hiển thị ảnh kết quả với kích thước tùy chỉnh
            res_plotted = result.plot()
            res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
            st.image(res_rgb, caption="Ảnh AI nhận diện", width=display_width)

            # Xử lý kết quả text
            detected_class_indices = result.boxes.cls.cpu().numpy().astype(int)
            names = model.names
            detected_raw_labels = set([names[idx] for idx in detected_class_indices])

            st.divider()

            if len(detected_raw_labels) == 0:
                st.warning("⚠️ Không tìm thấy mã nhựa nào!")
            else:
                st.success(f"✅ Đã phát hiện: {len(detected_raw_labels)} loại mã")

                for raw_label in detected_raw_labels:
                    info = get_plastic_info(raw_label)

                    if info:
                        with st.expander(f"📌 Chi tiết: {info['name']}", expanded=True):
                            st.write(f"**📝 Mô tả:** {info['desc']}")
                            c1, c2 = st.columns(2)
                            with c1:
                                if info["recyclable"]:
                                    st.success(
                                        f"♻️ **Tái chế:** {info['recycle_level']}"
                                    )
                                else:
                                    st.error(f"🚫 **Tái chế:** {info['recycle_level']}")
                            with c2:
                                st.info(f"🌡️ **Chịu nhiệt:** {info['heat_resistance']}")
                            st.warning(f"🛡️ **An toàn:** {info['safety']}")
                            if info.get("notes"):
                                st.caption(f"💡 *Lưu ý: {info['notes']}*")
                    else:
                        st.info(
                            f"Đã tìm thấy loại '{raw_label}' nhưng chưa có dữ liệu."
                        )
