import xml.etree.ElementTree as ET
import os
from pathlib import Path

def convert_cvat_to_yolo(xml_path, output_labels_dir):
    """
    将CVAT格式的XML标注文件转换为YOLO格式
    :param xml_path: annotations.xml文件路径
    :param output_labels_dir: 转换后txt标注文件的输出目录
    """
    # 创建输出目录（如labels/train或labels/val）
    Path(output_labels_dir).mkdir(parents=True, exist_ok=True)
    
    # 解析XML
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # 遍历所有图像
    for image in root.iter('image'):
        img_name = image.attrib['name']  # 图像文件名（如"images/0.png"）
        img_width = int(image.attrib['width'])  # 图像宽度
        img_height = int(image.attrib['height'])  # 图像高度
        
        # 提取图像纯文件名（不含路径和后缀）
        img_basename = os.path.splitext(os.path.basename(img_name))[0]
        yolo_txt_path = os.path.join(output_labels_dir, f"{img_basename}.txt")
        
        with open(yolo_txt_path, 'w') as f:
            # 遍历该图像中的所有牛
            for box in image.iter('box'):
                # 过滤类别（只保留"cow"）
                if box.attrib['label'] != 'cow':
                    continue
                
                # 提取边界框坐标（xtl:左x，ytl:上y，xbr:右x，ybr:下y）
                xtl = float(box.attrib['xtl'])
                ytl = float(box.attrib['ytl'])
                xbr = float(box.attrib['xbr'])
                ybr = float(box.attrib['ybr'])
                
                # 提取可见性属性（可选：过滤不可见的目标）
                is_visible = box.find("attribute[@name='is_visible']").text
                # 如需只保留可见目标，取消下面一行注释
                # if is_visible != 'true':
                #     continue
                
                # 转换为YOLO格式（归一化坐标）
                center_x = (xtl + xbr) / 2 / img_width  # 中心点x（归一化）
                center_y = (ytl + ybr) / 2 / img_height  # 中心点y（归一化）
                width = (xbr - xtl) / img_width  # 宽（归一化）
                height = (ybr - ytl) / img_height  # 高（归一化）
                
                # 类别ID（仅"cow"一类，ID=0）
                class_id = 0
                
                # 写入txt文件（保留6位小数）
                f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
    
    print(f"转换完成！YOLO格式标注文件已保存至：{output_labels_dir}")

# 使用示例
if __name__ == "__main__":
    xml_path = "./dataset/annotations.xml"  # 你的XML文件路径
    output_labels_dir = "./dataset/labels/train"  # 输出目录（需与图像目录对应）
    convert_cvat_to_yolo(xml_path, output_labels_dir)
