import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('runs/train1\yolo11-C3k2-UIB-200\weights/best.pt') # select your model.pt path
    model.predict(source='hwimage/262',
                  imgsz=640,
                  project='runs/detect/all/a',
                  name='uib',
                  save=True,
                  classes=(0,1,2,3,4,5,6),
                )