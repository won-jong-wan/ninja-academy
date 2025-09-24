import cv2
import numpy as np
import mediapipe as mp
import os
import glob

class BackgroundChanger:
    def __init__(self, background_image_path=None):
        # MediaPipe 셀피 세그멘테이션 초기화
        self.mp_selfie_segmentation = mp.solutions.selfie_segmentation
        self.selfie_segmentation = self.mp_selfie_segmentation.SelfieSegmentation(
            model_selection=1  # 0: 일반 모델, 1: 고화질 모델
        )
        
        # 배경 이미지 로드
        self.background_image = None
        if background_image_path:
            self.load_background(background_image_path)
    
    def get_image_files(self, folder_path):
        """폴더 내의 이미지 파일들을 찾아 반환합니다."""
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp']
        image_files = []
        
        for extension in image_extensions:
            pattern = os.path.join(folder_path, extension)
            image_files.extend(glob.glob(pattern))
            # 대문자 확장자도 확인
            pattern_upper = os.path.join(folder_path, extension.upper())
            image_files.extend(glob.glob(pattern_upper))
        
        return sorted(image_files)
    
    def select_background_from_folder(self, folder_path):
        """폴더에서 배경 이미지를 선택합니다."""
        if not os.path.exists(folder_path):
            print(f"폴더가 존재하지 않습니다: {folder_path}")
            return False
        
        if not os.path.isdir(folder_path):
            print(f"지정한 경로는 폴더가 아닙니다: {folder_path}")
            return False
        
        image_files = self.get_image_files(folder_path)
        
        if not image_files:
            print(f"폴더에 이미지 파일이 없습니다: {folder_path}")
            return False
        
        print(f"\n{folder_path} 폴더의 이미지 파일들:")
        print("-" * 50)
        
        for i, file_path in enumerate(image_files, 1):
            filename = os.path.basename(file_path)
            print(f"{i}. {filename}")
        
        print("-" * 50)
        
        while True:
            try:
                choice = input(f"선택할 이미지 번호 (1-{len(image_files)}) 또는 'c'를 눌러 취소: ").strip()
                
                if choice.lower() == 'c':
                    print("배경 이미지 선택이 취소되었습니다.")
                    return False
                
                choice_num = int(choice)
                if 1 <= choice_num <= len(image_files):
                    selected_file = image_files[choice_num - 1]
                    return self.load_background(selected_file)
                else:
                    print(f"1에서 {len(image_files)} 사이의 번호를 입력하세요.")
            
            except ValueError:
                print("올바른 번호를 입력하세요.")
    
    def load_background(self, image_path):
        """배경 이미지를 로드하고 크기를 조정합니다."""
        try:
            # 폴더 경로인지 확인
            if os.path.isdir(image_path):
                return self.select_background_from_folder(image_path)
            
            # 파일 경로인 경우
            self.background_image = cv2.imread(image_path)
            if self.background_image is None:
                print(f"배경 이미지를 불러올 수 없습니다: {image_path}")
                return False
            else:
                # print(f"배경 이미지가 로드되었습니다: {os.path.basename(image_path)}")
                return True
        except Exception as e:
            print(f"배경 이미지 로드 중 오류: {e}")
            return False
    
    def resize_background(self, target_height, target_width):
        """배경 이미지를 웹캠 크기에 맞게 조정합니다."""
        if self.background_image is not None:
            return cv2.resize(self.background_image, (target_width, target_height))
        else:
            # 기본 배경 (파란색)
            return np.full((target_height, target_width, 3), (255, 100, 100), dtype=np.uint8)
    
    def process_frame(self, frame):
        """프레임을 처리하여 배경을 변경합니다."""
        height, width, _ = frame.shape
        
        # RGB로 변환 (MediaPipe는 RGB를 사용)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 세그멘테이션 수행
        results = self.selfie_segmentation.process(rgb_frame)
        
        # 마스크 생성 (사람: 1, 배경: 0)
        mask = results.segmentation_mask
        
        # 마스크를 부드럽게 만들기 (블러 적용)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        
        # 마스크를 3채널로 확장
        mask_3channel = np.dstack([mask, mask, mask])
        
        # 배경 이미지 준비
        background = self.resize_background(height, width)
        
        # 배경 합성
        output_frame = (frame * mask_3channel + 
                       background * (1 - mask_3channel)).astype(np.uint8)
        
        return output_frame, mask

def main():
    # 웹캠 초기화
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("웹캠을 열 수 없습니다.")
        return
    
    # 배경 체인저 초기화
    bg_changer = BackgroundChanger()
    
    # print("웹캠이 시작되었습니다.")
    # print("키보드 단축키:")
    # print("'b' - 배경 이미지 변경")
    # print("'s' - 스크린샷 저장")
    # print("'q' - 종료")
    bg_changer.load_background("background/1.png")  # 기본 폴더 설정
    
    # 배경 변경 플래그
    change_background_requested = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("프레임을 읽을 수 없습니다.")
            break
        
        # 배경 변경이 요청된 경우
        if change_background_requested:
            print("\n새로운 배경을 선택하세요:")
            print("- 이미지 파일 경로를 입력하면 해당 이미지를 사용합니다")
            print("- 폴더 경로를 입력하면 폴더 내 이미지를 선택할 수 있습니다")
            print("- 'c'를 입력하면 취소합니다")
            
            user_input = input("경로를 입력하세요: ").strip()
            
            if user_input.lower() != 'c':
                bg_changer.load_background(user_input)
            else:
                print("배경 변경이 취소되었습니다.")
            
            change_background_requested = False
        
        # 프레임 처리
        processed_frame, mask = bg_changer.process_frame(frame)
        
        # 결과 출력을 위한 화면 구성
        original_resized = cv2.resize(frame, (320, 240))
        processed_resized = cv2.resize(processed_frame, (320, 240))
        mask_colored = cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
        mask_resized = cv2.resize(mask_colored, (320, 240))
        
        # 3개 화면을 하나로 합치기
        top_row = np.hstack([original_resized, processed_resized])
        bottom_row = np.hstack([mask_resized, np.zeros((240, 320, 3), dtype=np.uint8)])
        combined = np.vstack([top_row, bottom_row])
        
        # 텍스트 추가
        cv2.putText(combined, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(combined, "Background Changed", (330, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(combined, "Mask", (10, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # cv2.imshow('Background Changer', combined)
        cv2.imshow('Result', processed_frame)
        
        # 키보드 입력 처리
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('b'):
            change_background_requested = True
        elif key == ord('s'):
            # 스크린샷 저장
            cv2.imwrite('screenshot.jpg', processed_frame)
            print("스크린샷이 저장되었습니다: screenshot.jpg")
    
    # 정리
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 필요한 라이브러리 설치 안내
    try:
        import mediapipe
    except ImportError:
        print("MediaPipe가 설치되지 않았습니다.")
        print("다음 명령어로 설치하세요: pip install mediapipe")
        exit()
    
    main()
