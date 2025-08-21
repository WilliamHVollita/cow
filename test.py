from ultralytics import YOLO
import cv2

# 加载训练好的模型
model = YOLO('runs/detect/train13/weights/best.pt')

# 检测单张图片
image_path = './dataset/images/train/3.png'  # 待检测图片路径
results = model(image_path)

# 计数并可视化结果
count = len(results[0].boxes)  # 边界框数量=牛数量
print(f"牛数量：{count}")

# 保存带检测框的图片（可选）
annotated_img = results[0].plot()
cv2.imwrite('result_' + image_path.split(sep = '/')[-1].split(sep = '.')[0] + '.jpg', annotated_img)