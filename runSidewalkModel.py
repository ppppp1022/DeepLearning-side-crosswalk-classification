import torch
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
import json
import os
from datetime import datetime

def overlay_instances(img, img_path, prediction, location=None):
    # 원본 이미지를 경로에서 직접 로드하여 색상 보존
    if img_path:
        # PIL로 원본 이미지 로드
        ori_img_pil = Image.open(img_path)
        # RGB 모드로 변환 (필요한 경우)
        if ori_img_pil.mode != 'RGB':
            ori_img_pil = ori_img_pil.convert('RGB')
        ori_img_pil = ori_img_pil.resize((512, 512))
        # numpy 배열로 변환
        ori_img = np.array(ori_img_pil)
    else:
        # img_path가 없는 경우 기존 방식 사용
        if isinstance(img, Image.Image):
            # PIL Image인 경우
            if img.mode != 'RGB':
                img = img.convert('RGB')
            ori_img = np.array(img)
        else:
            # 텐서인 경우
            ori_img = img.mul(255).permute(1, 2, 0).byte().numpy().copy()
    
    # 장애물 탐지 여부 확인
    has_obstacle = False
    obstacle_count = 0
    
    # bounding box 그리기
    prediction_ = prediction[0]
    print(prediction_['boxes'])
    
    for idx in range(len(prediction_['boxes'])):
        score = prediction_['scores'][idx].cpu().detach().numpy().item()
        label = prediction_['labels'][idx].cpu().detach().numpy().item()
        
        if label == 1 and score < 0.6:
            continue
        if label == 2 and score < 0.6:
            continue
        if label == 4 and score < 0.01:
            continue
            
        box = prediction_['boxes'][idx].cpu().detach().numpy()
        x1, y1, x2, y2 = box
        
        # 레이블 4 (장애물) 탐지 확인
        if label == 4 and score >= 0.01:
            has_obstacle = True
            obstacle_count += 1
        
        if label == 1:
            cv2.rectangle(ori_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(ori_img, 'dot', (int(x1), int(y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        elif label == 2:
            cv2.rectangle(ori_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(ori_img, 'line', (int(x1), int(y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        elif label == 4:
            cv2.rectangle(ori_img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
            cv2.putText(ori_img, 'Obstacle', (int(x1), int(y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    # 분석 결과 저장 (위치 정보 포함)
    analysis_result = {
        'timestamp': datetime.now().isoformat(),
        'location': location,
        'has_obstacle': has_obstacle,
        'obstacle_count': obstacle_count,
        'image_path': img_path,
        'safety_status': 'safe' if not has_obstacle else 'danger'
    }
    
    # 결과를 JSON 파일로 저장
    save_analysis_result(analysis_result)
    
    # numpy 배열을 PIL Image로 변환하여 반환
    return Image.fromarray(ori_img), has_obstacle

def save_analysis_result(result):
    """분석 결과를 JSON 파일로 저장"""
    results_dir = './analysis_results'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    results_file = os.path.join(results_dir, 'sidewalk_analysis.json')
    
    # 기존 결과 읽기
    if os.path.exists(results_file):
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
        except:
            existing_results = []
    else:
        existing_results = []
    
    # 새 결과 추가
    existing_results.append(result)
    
    # 최근 100개 결과만 유지
    if len(existing_results) > 100:
        existing_results = existing_results[-100:]
    
    # 파일에 저장
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(existing_results, f, ensure_ascii=False, indent=2)

# 1. 디바이스 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. 모델 생성 및 weight 로드
model = fasterrcnn_resnet50_fpn(pretrained=False, num_classes=5)  # 클래스 수에 맞게 수정
model.load_state_dict(torch.load('/Users/pcy/Documents/DeepLearning/sidewalk_predictor_finalver.pth', map_location=device))
model.to(device)
model.eval()

def runModel(location=None):
    img_path = GetImage.getNewImage(1)[0]
    image, image_tensor = GetImage.imgLoader(img_path)
    
    # 4. 추론
    with torch.no_grad():
        prediction = model([image_tensor])
    
    result_image, has_obstacle = overlay_instances(image_tensor, img_path, prediction=prediction, location=location)
    
    # PIL Image를 base64로 인코딩하여 웹에서 사용할 수 있도록 변환
    img_buffer = io.BytesIO()
    result_image.save(img_buffer, format='PNG')
    img_buffer.seek(0)
    img_base64 = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
    
    return img_base64, has_obstacle

# 분석 기록 조회 함수
def get_analysis_history():
    """저장된 분석 기록을 반환"""
    results_file = './analysis_results/sidewalk_analysis.json'
    if os.path.exists(results_file):
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []
    return []