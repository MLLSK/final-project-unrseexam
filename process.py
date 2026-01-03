
import os
import numpy as np
import cv2
import mediapipe as mp
import glob
import shutil
from collections import defaultdict
from tensorflow.keras.models import load_model
from ultralytics import YOLO

class Processor:
    def __init__(self, lstm_data_dir='lstm_data', yolo_model_path='yolo_v4.pt'):
        print("Initializing Processor...")
        self.lstm_data_dir = lstm_data_dir
        self.yolo_model_path = yolo_model_path

        self.actions_class_0 = [
            'open_needle_package', 'click_needle', 'extract_saline',
            'vial_insert_saline', 'extract_vial', 'give_medication'
        ]
        self.actions_class_2 = ['open_vial', 'disinfect', 'rotate_vial']
        self.all_actions = self.actions_class_0 + self.actions_class_2

        self.models = {}
        self.scalers = {}
        self._load_all_models()

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, max_num_hands=2,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )

        if os.path.exists(self.yolo_model_path):
            self.yolo_model = YOLO(self.yolo_model_path)
            print(f"YOLO model loaded from: {self.yolo_model_path}")
        else:
            self.yolo_model = None
            print(f"Warning: YOLO model not found at {self.yolo_model_path}")

        self.mediapipe_dim = 2 * 21 * 2
        self.yolo_dim = 3
        self.total_feature_dim = self.mediapipe_dim + self.yolo_dim
        print("Processor initialized successfully.")

    def _load_all_models(self):
        print("Loading LSTM models and scalers...")
        for action in self.all_actions:
            model_path = os.path.join(self.lstm_data_dir, f'{action}_lstm_model.h5')
            scaler_path = os.path.join(self.lstm_data_dir, f'{action}_scaler_params.npy')
            if os.path.exists(model_path):
                self.models[action] = load_model(model_path)
            else:
                print(f"  - Warning: Model file not found for {action} at {model_path}")
            if os.path.exists(scaler_path):
                self.scalers[action] = np.load(scaler_path, allow_pickle=True)
            else:
                self.scalers[action] = None

    def extract_features_from_video(self, video_path, yolo_class_id, target_frames=30):
        if not os.path.exists(video_path):
            print(f"Error: Video file not found at {video_path}")
            return None
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            return None

        frame_indices = np.linspace(0, total_frames - 1, target_frames, dtype=int)
        video_features = []

        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                video_features.append(np.zeros(self.total_feature_dim))
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand_results = self.hands.process(rgb_frame)
            mediapipe_features = np.zeros(self.mediapipe_dim)
            if hand_results.multi_hand_landmarks:
                hands_data = []
                for hand_landmarks, handedness in zip(hand_results.multi_hand_landmarks, hand_results.multi_handedness):
                    landmarks = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark]).flatten()
                    hands_data.append({'label': handedness.classification[0].label, 'landmarks': landmarks})
                hands_data.sort(key=lambda x: x['label'])
                for i, hand in enumerate(hands_data[:2]):
                    mediapipe_features[i*42:(i+1)*42] = hand['landmarks']

            yolo_features = np.zeros(self.yolo_dim)
            if self.yolo_model:
                results = self.yolo_model(frame, classes=[yolo_class_id], conf=0.2, verbose=False)
                if len(results) > 0 and len(results[0].boxes) > 0:
                    best_box = results[0].boxes[0]
                    x1, y1, x2, y2 = best_box.xyxy.cpu().numpy().flatten()
                    center_x = (x1 + x2) / 2 / frame.shape[1]
                    center_y = (y1 + y2) / 2 / frame.shape[0]
                    yolo_features = np.array([1.0, center_x, center_y])

            combined_features = np.concatenate([mediapipe_features, yolo_features])
            video_features.append(combined_features)

        cap.release()
        return np.array(video_features).reshape(1, target_frames, self.total_feature_dim)

    def predict_video_actions(self, video_path, actions_to_run, yolo_class_id):
        print(f"\nProcessing video: {os.path.basename(video_path)} for YOLO class {yolo_class_id}")
        features = self.extract_features_from_video(video_path, yolo_class_id)
        if features is None:
            print("  - Feature extraction failed.")
            return None

        predictions = {}
        for action in actions_to_run:
            if action in self.models:
                model = self.models[action]
                scaler = self.scalers[action]
                processed_features = features
                if scaler is not None:
                    X_mean, X_std = scaler
                    processed_features = (features - X_mean) / X_std

                try:
                    confidence = model.predict(processed_features, verbose=0)[0][0]
                    prediction = 1 if confidence > 0.5 else 0
                    predictions[action] = {'prediction': prediction, 'confidence': float(confidence)}
                    print(f"  - Action '{action}': {'Correct' if prediction == 1 else 'Incorrect'} (Confidence: {confidence:.4f})")
                except Exception as e:
                    print(f"  - Error predicting action '{action}': {e}")
                    predictions[action] = {'prediction': None, 'confidence': 0.0, 'error': str(e)}
        return predictions

    def close(self):
        self.hands.close()
        print("MediaPipe resources released.")

def find_video_files(directory):
    video_files = []
    for ext in ('*.mp4', '*.avi', '*.mov', '*.mkv'):
        video_files.extend(glob.glob(os.path.join(directory, ext)))
    return video_files

def display_best_videos(all_results):
    print("\n" + "="*60)
    print("           Highest Confidence Videos per Action (Correct Only)          ")
    print("="*60)

    for action, records in all_results.items():
        correct_predictions = [r for r in records if r['prediction'] == 1]

        if not correct_predictions:
            print(f"\nAction: {action}")
            print("  - No correct predictions found.")
            continue

        best_record = max(correct_predictions, key=lambda x: x['confidence'])
        
        print(f"\nAction: {action}")
        print(f"  - Video: {os.path.basename(best_record['video_path'])}")
        print(f"  - Confidence: {best_record['confidence']:.4f}")

    print("\n" + "="*60)

def main():
    # Hardcoded input directory path
    input_dir = "D:\\test"

    # --- Setup for Demonstration ---
    print(f"--- Running Demonstration using input directory: '{input_dir}' ---")
    # Create the directory structure
    vial_demo_dir = os.path.join(input_dir, 'vial')
    needle_demo_dir = os.path.join(input_dir, 'needle')
    os.makedirs(vial_demo_dir, exist_ok=True)
    os.makedirs(needle_demo_dir, exist_ok=True)

    # Find some sample videos to copy
    # Using existing folders 'output_clips/0' for needle and 'output_clips/2' for vial
    sample_needle_videos = glob.glob('output_clips/0/*.mp4')
    sample_vial_videos = glob.glob('output_clips/2/*.mp4')

    # Copy one sample video to each directory if they don't exist
    if sample_needle_videos and not find_video_files(needle_demo_dir):
        shutil.copy(sample_needle_videos[0], needle_demo_dir)
        print(f"Copied sample needle video to {needle_demo_dir}")

    if sample_vial_videos and not find_video_files(vial_demo_dir):
        shutil.copy(sample_vial_videos[0], vial_demo_dir)
        print(f"Copied sample vial video to {vial_demo_dir}")
    # --- End of Setup ---

    processor = Processor()

    vial_dir = os.path.join(input_dir, 'vial')
    needle_dir = os.path.join(input_dir, 'needle')

    if not os.path.isdir(vial_dir) or not os.path.isdir(needle_dir):
        print(f"Error: Make sure the '{input_dir}' directory contains both 'vial' and 'needle' subdirectories.")
        return

    vial_videos = find_video_files(vial_dir)
    needle_videos = find_video_files(needle_dir)

    all_results = defaultdict(list)

    # Process vial videos (class_id = 2)
    for video_path in vial_videos:
        results = processor.predict_video_actions(video_path, processor.actions_class_2, yolo_class_id=2)
        if results:
            for action, result in results.items():
                all_results[action].append({'video_path': video_path, **result})

    # Process needle videos (class_id = 0)
    for video_path in needle_videos:
        results = processor.predict_video_actions(video_path, processor.actions_class_0, yolo_class_id=0)
        if results:
            for action, result in results.items():
                all_results[action].append({'video_path': video_path, **result})

    display_best_videos(all_results)

    log_file = "prediction_log.txt"
    print(f"\nSaving all prediction records to {log_file}...")
    with open(log_file, 'w', encoding='utf-8') as f:
        for action, records in sorted(all_results.items()):
            f.write(f"--- Action: {action} ---\n")
            for record in sorted(records, key=lambda x: x['confidence'], reverse=True):
                pred_text = 'Correct' if record.get('prediction') == 1 else 'Incorrect'
                f.write(f"  - Video: {record['video_path']}, Prediction: {pred_text}, Confidence: {record.get('confidence', 0.0):.4f}\n")
            f.write("\n")
    print("Log file saved.")

    processor.close()

    # Clean up the demo directory structure after run
    # print(f"Cleaning up demonstration directory: {input_dir}")
    # shutil.rmtree(input_dir)

if __name__ == '__main__':
    main()
