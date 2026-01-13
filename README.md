
# AI Phân loại Nhựa Tái Chế

## Hướng dẫn chạy project

### 1. Cài môi trường ảo

Tạo môi truờng
```bash
  python3 -m venv venv
```

Bật môi trường ảo lên mỗi lần chạy project
```bash
source venv/bin/activate
```

Cài thư viện
```bash
pip install -r requirements.txt
```

### 2. Train model
Bạn có thể train thêm, hoặc dùng model đã train sẵn

1. Extract dataset `Plastic Recycling Code.v2i.yolov8.zip`

2. Train model
```bash
python3 ./train_yolo.py
```
3. Các kết quả train được lưu trong folder theo dạng `runs/run_2026-01-12_21-48-42`

Model được lưu ở folder theo dạng đường dẫn `runs/run_2026-01-12_21-48-42/weights/best.pt`

### 3. Chạy web demo
Có thể thay model ở trong file `app.py` ở dòng 10, thay đường dẫn đến model đã train MODEL_PATH = "runs/run_2026-01-12_21-48-42/weights/best.pt"

Chạy web
```bash
streamlit run app.py
```