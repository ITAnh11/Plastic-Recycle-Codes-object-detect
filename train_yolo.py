import os
import json
import shutil
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from ultralytics import YOLO


def main():

    # ---------------------------------------------------------
    # 1. THIẾT LẬP THƯ MỤC LƯU TRỮ TÙY CHỈNH (CUSTOM OUTPUT)
    # ---------------------------------------------------------
    # Tạo tên folder theo thời gian như bạn muốn
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_folder = os.path.join("runs", f"run_{timestamp}")
    os.makedirs(output_folder, exist_ok=True)

    # ---------------------------------------------------------
    # 2. KHỞI TẠO VÀ HUẤN LUYỆN (TRAINING)
    # ---------------------------------------------------------
    print("--> Đang khởi tạo model YOLOv8...")
    model = YOLO("yolov8n.pt")

    # Bắt đầu huấn luyện
    # Lưu ý: results sẽ chứa thông tin về đường dẫn lưu kết quả mặc định của YOLO
    results = model.train(
        data="Plastic Recycling Code.v2i.yolov8/data.yaml",
        epochs=100,
        imgsz=640,
        project="runs",  # Thư mục gốc chứa các lần chạy
        name=os.path.basename(output_folder),  # Tên folder con do YOLO tự sinh
        exist_ok=True,  # Cho phép ghi đè nếu cần test nhanh
    )

    print(f"\n--> Đang xử lý và lưu kết quả tùy chỉnh vào: {output_folder}")

    # ---------------------------------------------------------
    # 3. LƯU MODEL VÀ LABELS
    # ---------------------------------------------------------

    # A. Lưu Model
    # YOLO dùng .pt (PyTorch), không dùng .h5 (Keras).
    # Ta sẽ copy file best.pt từ thư mục chạy của YOLO sang thư mục của bạn.
    source_weights = os.path.join(model.trainer.save_dir, "weights", "best.pt")
    target_weights = os.path.join(output_folder, "plastic_classifier_best.pt")

    if os.path.exists(source_weights):
        shutil.copy(source_weights, target_weights)
        print(f"--> Đã lưu model tại: {target_weights}")
    else:
        print("Cảnh báo: Không tìm thấy file weights/best.pt")

    # B. Lưu file Labels (.json)
    # Trong YOLO, danh sách nhãn nằm ở model.names
    labels = model.names
    # labels là dict dạng {0: 'PET', 1: 'HDPE'...}, ta lưu trực tiếp
    with open(os.path.join(output_folder, "labels.json"), "w") as f:
        json.dump(labels, f, indent=4)
    print("--> Đã lưu file labels.json")

    # ---------------------------------------------------------
    # 4. VẼ BIỂU ĐỒ (DỰA TRÊN LOG CỦA YOLO)
    # ---------------------------------------------------------
    # YOLO lưu lịch sử train trong file results.csv
    csv_path = os.path.join(model.trainer.save_dir, "results.csv")

    if os.path.exists(csv_path):
        # Đọc file CSV, xóa khoảng trắng thừa ở tên cột
        df = pd.read_csv(csv_path)
        df.columns = [x.strip() for x in df.columns]

        # Lưu file history.csv sang thư mục của bạn
        df.to_csv(os.path.join(output_folder, "history.csv"), index=False)

        # Chuẩn bị dữ liệu vẽ
        # YOLO Object Detection không có "Accuracy" đơn thuần.
        # Chỉ số đánh giá chính xác nhất là mAP50 (Mean Average Precision).
        # Ta sẽ coi mAP50 tương đương với "Validation Accuracy".

        epochs_range = df["epoch"]

        # Lấy dữ liệu Loss (Tổng hợp box_loss, cls_loss, dfl_loss)
        train_loss = df["train/box_loss"] + df["train/cls_loss"] + df["train/dfl_loss"]
        val_loss = df["val/box_loss"] + df["val/cls_loss"] + df["val/dfl_loss"]

        # Lấy dữ liệu Precision/Accuracy
        # mAP50 là độ chính xác trung bình
        val_accuracy = df["metrics/mAP50(B)"]

        plt.figure(figsize=(12, 6))

        # --- Vẽ biểu đồ Accuracy (Dùng mAP50 làm đại diện) ---
        plt.subplot(1, 2, 1)
        # YOLO không tính accuracy trên tập train theo từng epoch như Keras,
        # nên ta chỉ vẽ mAP của tập Val.
        plt.plot(
            epochs_range,
            val_accuracy,
            label="Validation mAP50 (Accuracy)",
            color="orange",
        )
        plt.xlabel("Epochs")
        plt.ylabel("mAP50")
        plt.legend(loc="lower right")
        plt.title("Performance (mAP50)")
        plt.grid(True)

        # --- Vẽ biểu đồ Loss ---
        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, train_loss, label="Training Loss")
        plt.plot(epochs_range, val_loss, label="Validation Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend(loc="upper right")
        plt.title("Training & Validation Loss")
        plt.grid(True)

        # Lưu ảnh
        plot_path = os.path.join(output_folder, "training_plot.png")
        plt.savefig(plot_path)
        print(f"--> Đã lưu biểu đồ tại: {plot_path}")
        plt.close()
    else:
        print("Không tìm thấy file results.csv để vẽ biểu đồ.")


if __name__ == "__main__":
    main()
