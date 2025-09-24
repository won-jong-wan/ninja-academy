import cv2
import mediapipe as mp
import numpy as np

def clone_image(image):

    # MediaPipe Selfie Segmentation 초기화
    mp_selfie_segmentation = mp.solutions.selfie_segmentation
    segmentation = mp_selfie_segmentation.SelfieSegmentation(model_selection=1)

    # 이미지 좌우 반전 및 RGB 변환
    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # MediaPipe로 이미지 분할
    results = segmentation.process(image_rgb)
    
    # =========================================================
    # 수정된 마스크 및 합성 로직
    # =========================================================
    # 마스크의 임계값을 높여 선명하게 만듭니다 (0.9가 좋은 값입니다)
    # True/False로 이루어진 3채널 마스크 생성
    mask = np.stack((results.segmentation_mask,) * 3, axis=-1) > 0.9

    # 원본 배경(사람이 없는 부분)만 남깁니다.
    original_background = np.where(mask, np.zeros_like(image), image)

    # 사람만 분리한 이미지
    person_image = np.where(mask, image, np.zeros_like(image))

    # 왼쪽 분신 이미지 (원본 이미지를 반전)
    person_image_left = cv2.flip(person_image, 1)

    # 최종 이미지 합성을 위한 빈 캔버스 준비
    final_image = np.zeros_like(image)
    
    # 캔버스에 배경을 먼저 붙입니다.
    final_image = final_image + original_background

    # 원본 인물을 중앙에 붙여넣습니다.
    final_image = np.where(mask, image, final_image)
    
    # 왼쪽 분신을 왼쪽에 붙여넣습니다.
    # 사람 영역에만 복제 인물을 붙여넣습니다.
    mask_left = cv2.flip(mask.astype(np.uint8), 1).astype(bool)
    final_image = np.where(mask_left, person_image_left, final_image)

    return final_image

def main():
    # OpenCV를 사용한 웹캠 설정
    cap = cv2.VideoCapture(0)
    print("실시간 분신 효과를 시작합니다. 'q'를 누르면 종료됩니다.")

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            continue
        # 이미지 좌우 반전 및 RGB 변환
        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # MediaPipe로 이미지 분할
        results = segmentation.process(image_rgb)
    
    # =========================================================
    # 수정된 마스크 및 합성 로직
    # =========================================================
    # 마스크의 임계값을 높여 선명하게 만듭니다 (0.9가 좋은 값입니다)
    # True/False로 이루어진 3채널 마스크 생성
        mask = np.stack((results.segmentation_mask,) * 3, axis=-1) > 0.9

    # 원본 배경(사람이 없는 부분)만 남깁니다.
        original_background = np.where(mask, np.zeros_like(image), image)

    # 사람만 분리한 이미지
        person_image = np.where(mask, image, np.zeros_like(image))

    # 왼쪽 분신 이미지 (원본 이미지를 반전)
        person_image_left = cv2.flip(person_image, 1)

    # 최종 이미지 합성을 위한 빈 캔버스 준비
        final_image = np.zeros_like(image)
    
    # 캔버스에 배경을 먼저 붙입니다.
        final_image = final_image + original_background

    # 원본 인물을 중앙에 붙여넣습니다.
        final_image = np.where(mask, image, final_image)
    
    # 왼쪽 분신을 왼쪽에 붙여넣습니다.
    # 사람 영역에만 복제 인물을 붙여넣습니다.
        mask_left = cv2.flip(mask.astype(np.uint8), 1).astype(bool)
        final_image = np.where(mask_left, person_image_left, final_image)
    
    # 결과 화면 출력
        cv2.imshow('Real-time AI Clone Effect with Original Background', final_image)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    # 종료
    cap.release()
    cv2.destroyAllWindows()