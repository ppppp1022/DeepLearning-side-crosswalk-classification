from PIL import Image
import torchvision.transforms as transforms
import os
import glob
import time

# 2. 감시할 폴더 설정
watch_folder = ['./sidewalk_images', './crosswalk_images']
image_extensions = ['*.jpg', '*.jpeg', '*.png']


# 3. 중복 방지를 위한 이전 파일 리스트 저장
processed_files_side = set()
processed_files_cross = set()

print("🔍 images/ 폴더 감시 시작...")

def imgLoader(img_path):
    image = Image.open(img_path)
    transformer = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5))
    ])
    img_tensor = transformer(image)
    return image, img_tensor

def getNewImage(category=1):
    current_files = []
    if category==1:
        for ext in image_extensions:
            current_files.extend(glob.glob(os.path.join(watch_folder[0], ext)))

        # 새로 추가된 파일만 감지
        new_files = [f for f in current_files if f not in processed_files_side]
        for file_path in sorted(new_files):
            processed_files_side.add(file_path)
        return new_files
    else:
        for ext in image_extensions:
            current_files.extend(glob.glob(os.path.join(watch_folder[1], ext)))

        # 새로 추가된 파일만 감지
        new_files = [f for f in current_files if f not in processed_files_cross]
        for file_path in sorted(new_files):
            processed_files_cross.add(file_path)
        return new_files