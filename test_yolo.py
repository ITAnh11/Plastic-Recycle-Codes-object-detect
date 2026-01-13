from ultralytics import YOLO
import cv2

# 1. Load mô hình đã train (Thay đúng đường dẫn file best.pt của bạn)
model_path = "runs/run_2026-01-12_21-48-42/weights/best.pt"
model = YOLO(model_path)

# 2. Đường dẫn đến ảnh hoặc video cần test
# Bạn có thể để đường dẫn đến 1 file ảnh ('test.jpg')
# hoặc cả thư mục chứa nhiều ảnh ('datasets/test/images')
source_path = "Plastic Recycling Code.v2i.yolov8/test/images"

# 3. Chạy dự đoán (Inference)
# conf=0.15: Mẹo quan trọng! Vì Recall của bạn thấp, hãy để conf thấp (0.15 - 0.20)
# để nó bắt được nhiều mã code mờ hơn.
results = model.predict(
    source=source_path,
    conf=0.15,  # Ngưỡng tự tin (Mặc định là 0.25)
    save=True,  # Lưu ảnh kết quả có vẽ khung
    project="runs/test",  # Thư mục lưu kết quả test
    name="ket_qua",  # Tên folder con
    exist_ok=True,  # Ghi đè nếu đã tồn tại
)

# 4. Hiển thị kết quả ngay lập tức (test nhiều ảnh)
for result in results:
    img = result.orig_img  # Ảnh gốc
    annotated_img = result.plot()  # Ảnh có vẽ khung

    # Hiển thị ảnh kết quả
    cv2.imshow("Annotated Image", annotated_img)
    cv2.waitKey(0)  # Nhấn phím bất kỳ để đóng cửa sổ
    cv2.destroyAllWindows()
