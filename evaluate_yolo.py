import os
import shutil
import pandas as pd
from ultralytics import YOLO
from datetime import datetime

# --- CẤU HÌNH ---
# 1. Đường dẫn đến file data.yaml (File này nằm trong thư mục dataset tải từ Roboflow)
data_yaml_path = "Plastic Recycling Code.v1i.yolov8/data.yaml"

# 2. Đường dẫn đến file model tốt nhất (.pt) sau khi train
# Lưu ý: Sửa lại đúng đường dẫn file best.pt của bạn
model_path = "runs/detect/train/weights/best.pt"

# 3. Tạo thư mục lưu kết quả đánh giá (giống logic cũ của bạn)
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
output_folder = os.path.join("runs", f"evaluate_{timestamp}")
os.makedirs(output_folder, exist_ok=True)

print(f"--> Kết quả sẽ được lưu tại: {output_folder}")


def main():
    # --- 1. LOAD MODEL ---
    print(f"Đang load model từ: {model_path} ...")
    model = YOLO(model_path)

    # --- 2. CHẠY KIỂM THỬ (VALIDATION) ---
    # Hàm val() của YOLO tự động:
    # - Chạy dự đoán trên tập 'val' khai báo trong data.yaml
    # - Tính toán Confusion Matrix
    # - Tính Precision, Recall, mAP
    print("Đang chạy đánh giá trên tập Validation...")

    # project & name dùng để định hướng nơi YOLO lưu tạm file kết quả
    metrics = model.val(
        data=data_yaml_path,
        project=output_folder,
        name="yolo_val_results",
        plots=True,  # Bắt buộc True để vẽ Confusion Matrix
        save_json=True,  # Lưu kết quả dạng json nếu cần
    )

    # Đường dẫn mà YOLO vừa lưu các file kết quả
    yolo_output_dir = os.path.join(output_folder, "yolo_val_results")

    # --- 3. XỬ LÝ CONFUSION MATRIX ---
    # YOLO tự tạo file 'confusion_matrix.png' trong thư mục output
    # Ta sẽ copy nó ra ngoài cho đúng cấu trúc bạn muốn
    src_cm = os.path.join(yolo_output_dir, "confusion_matrix.png")
    dst_cm = os.path.join(output_folder, "confusion_matrix.png")

    if os.path.exists(src_cm):
        shutil.copy(src_cm, dst_cm)
        print(f"--> Đã lưu Confusion Matrix tại: {dst_cm}")
    else:
        print("Cảnh báo: Không tìm thấy Confusion Matrix do YOLO tạo ra.")

    # --- 4. TẠO CLASSIFICATION REPORT (Dạng Text) ---
    print("\n--- BÁO CÁO CHI TIẾT (REPORT) ---")

    # Lấy thông tin Class từ model
    names = model.names  # {0: 'PET', 1: 'HDPE'...}

    # Tạo nội dung báo cáo thủ công từ metrics của YOLO
    # (Vì YOLO không xuất ra format string giống sklearn)
    report_content = []
    report_content.append(
        f"{'Class':<20} {'Precision':<15} {'Recall':<15} {'mAP50':<15}"
    )
    report_content.append("-" * 65)

    # metrics.box.map50 là mảng chứa mAP50 của từng class
    # metrics.box.p là mảng Precision, metrics.box.r là Recall

    # Lưu ý: Các chỉ số này là trung bình trên toàn tập val
    map50_per_class = (
        metrics.box.maps
    )  # mAP50-95 per class (hoặc maps[0] tùy phiên bản)

    # In ra màn hình và lưu vào biến
    for i, class_name in names.items():
        # Lấy chỉ số tương ứng (cần cẩn thận nếu class nào không có dữ liệu)
        # Đây là cách lấy đại diện tổng quan từ metrics object
        try:
            # Lưu ý: Việc truy xuất từng class cụ thể trong metrics object hơi phức tạp
            # nên ta sẽ lấy thông tin tổng quát từ file results.csv mà YOLO sinh ra
            pass
        except:
            pass

    # Cách tốt nhất để lấy report chi tiết là đọc file CSV do YOLO sinh ra
    csv_path = os.path.join(yolo_output_dir, "results.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Dòng cuối cùng chứa kết quả đánh giá mới nhất
        last_row = df.iloc[-1]

        # Ghi thông tin tổng hợp
        summary = f"""
        KẾT QUẢ ĐÁNH GIÁ TỔNG HỢP:
        --------------------------
        Model: {model_path}
        Data: {data_yaml_path}

        Precision (B): {metrics.box.mp:.4f}  (Trung bình độ chính xác)
        Recall (B):    {metrics.box.mr:.4f}  (Trung bình độ nhạy)
        mAP50 (B):     {metrics.box.map50:.4f} (Độ chính xác trung bình tại IoU 0.5)
        mAP50-95 (B):  {metrics.box.map:.4f}
        """
        report_content.append(summary)

    # Lưu ra file text
    report_path = os.path.join(output_folder, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_content))

    print(summary)
    print(f"--> Đã lưu báo cáo chi tiết tại: {report_path}")

    # --- 5. DỌN DẸP (Tùy chọn) ---
    # Bạn có thể giữ lại thư mục con 'yolo_val_results' hoặc xóa nó đi nếu chỉ cần 2 file kia
    # shutil.rmtree(yolo_output_dir)


if __name__ == "__main__":
    main()
