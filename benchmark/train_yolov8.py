import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO

DATASET_YAML = r'C:\Users\Tno\OneDrive\Lipnet_nchu\lip_dataset\dataset.yaml'
OUTPUT_DIR   = r'C:\Users\Tno\OneDrive\Lipnet_nchu\yolov8_lip'

if __name__ == '__main__':
    model = YOLO(r'C:\Users\Tno\yolov8n.pt')

    results = model.train(
        data=DATASET_YAML,
        epochs=50,
        imgsz=640,
        batch=16,
        patience=10,
        device=0,
        amp=False,
        workers=0,
        project=OUTPUT_DIR,
        name='lip_detect',
        exist_ok=True,
        verbose=True,
    )

    print('\n訓練完成！')
    print(f'最佳權重：{OUTPUT_DIR}\\lip_detect\\weights\\best.pt')
