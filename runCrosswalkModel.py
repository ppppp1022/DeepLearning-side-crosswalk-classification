import torch
import torchvision
from torchvision.models.detection.keypoint_rcnn import KeypointRCNNPredictor
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import numpy as np
import GetImage
import time
import io
import base64


def overlay_instances(img, img_path, prediction, thresholdy = 0.2, thresholdw=0.8):
    if img_path:
        ori_img_pil = Image.open(img_path)
        if ori_img_pil.mode != 'RGB':
            ori_img_pil = ori_img_pil.convert('RGB')
        ori_img_pil = ori_img_pil.resize((512, 512))
        # numpy 배열로 변환
        ori_img = np.array(ori_img_pil)

    # Convert PIL Image to numpy array
    else:
      if isinstance(img, Image.Image):
          img_np = np.array(img)
          ori_img = img_np.copy()
      else:
          ori_img = img.mul(255).permute(1, 2, 0).byte().numpy().copy()

    for idx in range(len(prediction[0]['boxes'])):
        score = prediction[0]['scores'][idx].cpu().detach().numpy().item()
        label = prediction[0]['labels'][idx].cpu().detach().numpy().item()

        if label == 1 and score < thresholdy:
            continue
        if label == 2 and score < thresholdw:
            continue

        # Draw keypoints
        if 'keypoints' in prediction[0]:
            kpts = prediction[0]['keypoints'][idx].cpu().detach().numpy()  # shape: [2, 3] (x, y, v)
            for i, (x, y, v) in enumerate(kpts):
                if v > 0:  # visibility flag
                    color = (0, 255, 0) if i == 0 else (0, 0, 255)  # different color for each keypoint
                    cv2.circle(ori_img, (int(x), int(y)), 5, color, -1)

            # Optionally draw line between keypoints
            if kpts[0][2] > 0 and kpts[1][2] > 0:
                pt1 = tuple(kpts[0][:2].astype(int))
                pt2 = tuple(kpts[1][:2].astype(int))
                if label == 1:
                    cv2.line(ori_img, pt1, pt2, (0, 255, 0), 2)
                elif label == 2:
                    cv2.line(ori_img, pt1, pt2, (255, 0, 0), 2)

    return Image.fromarray(ori_img)

# 1. 디바이스 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. 모델 생성 및 weight 로드
crosswalk_model = torchvision.models.detection.keypointrcnn_resnet50_fpn(pretrained=True)
num_classes = 3
in_features_box = crosswalk_model.roi_heads.box_predictor.cls_score.in_features
crosswalk_model.roi_heads.box_predictor  = FastRCNNPredictor(in_features_box, num_classes)

num_keypoints = 2
in_features_kp = crosswalk_model.roi_heads.keypoint_predictor.kps_score_lowres.in_channels
crosswalk_model.roi_heads.keypoint_predictor = KeypointRCNNPredictor(in_features_kp, num_keypoints)

crosswalk_model.load_state_dict(torch.load('/Users/pcy/Documents/DeepLearning/crosswalk_predictor_finalver.pth', map_location=device))
crosswalk_model.to(device)
crosswalk_model.eval()

def runModel():
    img_path = GetImage.getNewImage(2)[0]
    image, image_tensor = GetImage.imgLoader(img_path)

    # 4. 추론
    with torch.no_grad():
        prediction = crosswalk_model([image_tensor])
    result = overlay_instances(image_tensor, img_path, prediction=prediction, thresholdw=0.2, thresholdy=0.4)
    
    # PIL Image를 base64로 인코딩하여 웹에서 사용할 수 있도록 변환
    img_buffer = io.BytesIO()
    result.save(img_buffer, format='PNG')
    img_buffer.seek(0)
    img_base64 = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
    
    return img_base64