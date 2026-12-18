import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

# โหลดโมเดล
processor = AutoImageProcessor.from_pretrained("valentinafeve/yolos-fashionpedia")
model = AutoModelForObjectDetection.from_pretrained("valentinafeve/yolos-fashionpedia")

# อ่านรูปภาพแทนการเปิดกล้อง (เปลี่ยนชื่อไฟล์ให้ตรงกับรูปที่นำมาใส่)
frame = cv2.imread("6ae790d596c20359b508d4e0d56a5417.jpg")

# แปลงรูปภาพจาก OpenCV (BGR) เป็น RGB
rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# เตรียม input และพยากรณ์
inputs = processor(images=rgb_frame, return_tensors="pt")
outputs = model(**inputs)

# แปลงผลลัพธ์
results = processor.post_process_object_detection(
    outputs, threshold=0.7, target_sizes=[(frame.shape[0], frame.shape[1])]
)[0]

# วาดกรอบรอบวัตถุ
for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
    box = box.int().numpy()
    label_name = model.config.id2label[label.item()]
    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
    cv2.putText(frame, f"{label_name} {score:.2f}", (box[0], box[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# แสดงผลลัพธ์
cv2.imshow("Fashion Detection", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()