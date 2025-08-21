from ultralytics import YOLO
import multiprocessing  # 导入多进程模块

# Windows系统必须添加这行（解决多进程启动问题）
if __name__ == '__main__':
    multiprocessing.freeze_support()  # 仅Windows需要，Linux/Mac可省略
    
    # 加载预训练模型
    model = YOLO('./yolo11n.pt')
    
    # 训练模型（微调）
    model.train(
        data='cow.yaml',  # 配置文件路径
        epochs=200,
        batch=8,
        imgsz=640,
        device='0',  # 使用GPU，若没有GPU则改为'cpu'
        # workers=0  # 可选：Windows下若仍有问题，可将worker设为0（关闭多进程加载数据）
    )
