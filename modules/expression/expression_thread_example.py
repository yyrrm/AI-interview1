# modules/expression/expression_thread_example.py

import cv2
import threading
import queue
import tempfile
import os

# ✅ mediapipe 제거, py-feat로 얼굴 bbox만 사용
from feat import Detector

from modules.expression.emotion_recorg import emotion_detect
from modules.expression.emotion_stabilizer import emo_stabilizer
from modules.shared_flags import RUNNING

# 🔥 공용 카메라 프레임
from modules.camera.camera_manager import shared_frame_queue

# 결과 → main.py
expression_result_queue = queue.Queue(maxsize=5)

# ✅ py-feat Detector (얼굴 bbox만 뽑기 용도)
pyfeat_detector = Detector()


# =====================================================
# 🙂 표정 분석 스레드 (카메라 공유 버전)
# =====================================================
def expression_worker(emotion_detector=None, padding=20):
    print("🙂 Expression Thread Started")

    while RUNNING:

        # 카메라 프레임이 아직 없으면 패스
        if shared_frame_queue.empty():
            continue

        # 공용 프레임 사용
        frame = shared_frame_queue.get()

        h, w, _ = frame.shape

        result_data = None

        # =================================================
        # ✅ py-feat로 얼굴 bbox 얻기
        # =================================================
        x1 = y1 = x2 = y2 = None
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="exp_", suffix=".jpg")
            os.close(fd)
            cv2.imwrite(tmp_path, frame)

            fex = pyfeat_detector.detect(tmp_path, data_type="image")

            if len(fex) > 0 and fex.faceboxes is not None and len(fex.faceboxes) > 0:
                fb = fex.faceboxes.iloc[0]
                x1 = int(fb["FaceRectX"])
                y1 = int(fb["FaceRectY"])
                x2 = int(fb["FaceRectX"] + fb["FaceRectWidth"])
                y2 = int(fb["FaceRectY"] + fb["FaceRectHeight"])

        except Exception as e:
            print(f"❌ py-feat bbox error: {e}")

        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except:
                    pass

        if x1 is not None and y1 is not None and x2 is not None and y2 is not None:

            # 패딩 적용 + 이미지 범위 체크
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)

            if x2 > x1 and y2 > y1:
                crop = frame[y1:y2, x1:x2]

                # 감정 분석이 파일 기반이므로 이미지 저장 (원래 코드 유지)
                cv2.imwrite("exp_tmp.jpg", crop)

                emo_raw = None
                if emotion_detector is not None:
                    # 🔥 감정 모델이 있을 때만 실행
                    try:
                        emo_raw = emotion_detect("exp_tmp.jpg", emotion_detector)
                    except Exception as e:
                        print(f"❌ emotion_detect error: {e}")
                        emo_raw = None

                if emo_raw:
                    emo_smooth = emo_stabilizer(emo_raw)

                    result_data = {
                        "raw": emo_raw["emotions"],
                        "dominant": emo_raw["dominant"],
                        "smooth": emo_smooth["smoothed"] if emo_smooth else emo_raw["emotions"],
                    }

        # 최신 데이터만 유지
        if expression_result_queue.full():
            try:
                expression_result_queue.get_nowait()
            except:
                pass

        expression_result_queue.put((frame, result_data))

    print("🙂 Expression Thread Stopped")


# =====================================================
# ▶️ 스레드 시작 함수
# =====================================================
def start_expression_thread(emotion_detector=None):
    t_ex = threading.Thread(
        target=expression_worker,
        args=(emotion_detector,),
        daemon=True
    )
    t_ex.start()
    print("🚀 expression_thread_example 실행됨! (Camera 공유 버전)")
    return t_ex


# =====================================================
# 🔍 단독 테스트용 (원하면 나중에 사용)
# =====================================================
if __name__ == "__main__":
    from modules.camera.camera_manager import start_camera_thread
    import modules.shared_flags as flags

    flags.RUNNING = True
    start_camera_thread()

    # 지금은 감정모델 없음 → None
    start_expression_thread(None)

    while True:
        if not expression_result_queue.empty():
            frame, emo = expression_result_queue.get()

            if emo:
                print("dominant:", emo["dominant"])

            cv2.imshow("Expression Thread Debug", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            flags.RUNNING = False
            break

    cv2.destroyAllWindows()
