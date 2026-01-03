from ultralytics import YOLO
import cv2
import numpy as np
import time
import torch
import mediapipe
import os
import glob

def process_single_video(video_path, model, hands, output_file):
    """
    處理單一影片並將接觸記錄寫入指定的輸出檔案
    
    :param video_path: 影片路徑
    :param model: 已載入的YOLO模型
    :param hands: 已初始化的MediaPipe Hands
    :param output_file: 輸出的文字檔案物件
    :return: 二維陣列，包含該影片中各類別的接觸紀錄
    """
    video_name = os.path.basename(video_path)
    print(f"\n開始處理影片：{video_name}")
    output_file.write(f"\n=== 影片: {video_name} ===\n")
    
    # 開啟影片
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"錯誤: 無法開啟影片檔案: {video_path}")
        return None
    
    # 取得影片資訊
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"影片資訊：{total_frames} 影格，{fps:.2f} FPS")
    output_file.write(f"總影格數: {total_frames}, FPS: {fps:.2f}\n")
    
    num_classes = len(model.names)
    contact = [[] for _ in range(num_classes)]
    frame_count = 0
    
    start_time = time.time()
    
    while cap.isOpened():
        success, frame = cap.read()
        frame_count += 1
        
        if not success:
            print(f"影片 {video_name} 處理完成")
            break
        
        # 每隔5影格處理一次，提高效率
        if frame_count % 5 != 0:
            continue
        
        # 每處理100影格顯示一次進度
        if frame_count % 100 == 0:
            elapsed = time.time() - start_time
            eta = (total_frames - frame_count) * elapsed / frame_count if frame_count > 0 else 0
            print(f"處理到第 {frame_count}/{total_frames} 影格... ({(frame_count/total_frames*100):.1f}%) - ETA: {eta:.1f}秒")
        
        # 轉換為RGB以供MediaPipe使用
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 處理影像並偵測手部
        results_hands = hands.process(rgb_frame)
        
        # 執行YOLO偵測
        results_yolo = model(frame, conf=0.2, iou=0.1, max_det=7, device='cuda', verbose=False)
        
        hand_boxes = []
        # 如果偵測到手部
        if results_hands.multi_hand_landmarks:
            for hand_landmarks in results_hands.multi_hand_landmarks:
                # 計算手部邊界框
                h, w, _ = frame.shape
                x_min, y_min = w, h
                x_max, y_max = 0, 0
                for lm in hand_landmarks.landmark:
                    x, y = int(lm.x * w), int(lm.y * h)
                    if x < x_min: x_min = x
                    if x > x_max: x_max = x
                    if y < y_min: y_min = y
                    if y > y_max: y_max = y
                
                # 擴大手部邊界框以提高接觸偵測的靈敏度
                padding = 10
                hand_box = (x_min - padding, y_min - padding, x_max + padding, y_max + padding)
                hand_boxes.append(hand_box)
        
        # 檢查手部和物體的接觸
        boxes = results_yolo[0].boxes
        object_boxes = boxes.xyxy.cpu().numpy().astype(int)
        object_classes = boxes.cls.cpu().numpy().astype(int)
        
        for hand_box in hand_boxes:
            for i, obj_box in enumerate(object_boxes):
                if check_contact(hand_box, obj_box):
                    class_id = object_classes[i]
                    class_name = model.names[class_id]
                    
                    # 取得該類別的紀錄列表
                    class_records = contact[class_id]
                    
                    # 檢查是否為空或與前一個數據相差大於等於120
                    if not class_records or (frame_count - class_records[-1]) >= 120:
                        class_records.append(frame_count)
                        timestamp = frame_count / fps  # 將影格轉換為時間（秒）
                        contact_text = f"接觸 {class_name} (ID: {class_id}): 影格 {frame_count}, 時間點 {timestamp:.2f}秒"
                        print(contact_text)
                        output_file.write(f"{contact_text}\n")
                    
                    # 這裡的 break 只會跳出內層的 obj_box 迴圈，繼續檢查下一隻手
                    break
    
    # 釋放資源
    cap.release()
    
    # 寫入結果摘要
    for class_id, frames in enumerate(contact):
        if frames:
            class_name = model.names[class_id]
            output_file.write(f"類別 {class_name} (ID: {class_id}): 接觸次數 {len(frames)}\n")
    
    execution_time = time.time() - start_time
    print(f"處理 {video_name} 完成，耗時: {execution_time:.2f} 秒")
    output_file.write(f"處理時間: {execution_time:.2f} 秒\n")
    
    return contact

def check_contact(box1, box2):
    """
    檢查兩個邊界框是否重疊
    box: (x1, y1, x2, y2)
    """
    # 判斷水平方向是否有重疊
    if box1[0] > box2[2] or box2[0] > box1[2]:
        return False
    # 判斷垂直方向是否有重疊
    if box1[1] > box2[3] or box2[1] > box1[3]:
        return False
    return True

def process_video_folder(folder_path, output_txt_path, model_path):
    """
    處理資料夾中的所有影片並將結果存入單一文字檔
    
    :param folder_path: 包含影片的資料夾路徑
    :param output_txt_path: 輸出文字檔的路徑
    :param model_path: YOLO模型路徑
    """
    print(f"開始處理資料夾: {folder_path}")
    print(f"結果將儲存至: {output_txt_path}")
    
    # 載入YOLO模型
    model = YOLO(model_path)
    model.to('cuda')
    
    # 初始化MediaPipe Hands
    mp_hands = mediapipe.solutions.hands
    hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
    
    # 獲取資料夾中所有影片檔案
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(folder_path, ext)))
    
    if not video_files:
        print(f"錯誤: 在資料夾 {folder_path} 中找不到影片檔案")
        return
    
    print(f"找到 {len(video_files)} 個影片檔案")
    
    # 開啟輸出文字檔
    with open(output_txt_path, 'w', encoding='utf-8') as output_file:
        output_file.write("# 手部與物體接觸記錄\n")
        output_file.write(f"# 處理時間: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        output_file.write(f"# 資料夾: {os.path.abspath(folder_path)}\n")
        output_file.write(f"# 共 {len(video_files)} 個影片\n\n")
        
        # 處理每個影片
        total_start_time = time.time()
        all_contacts = []
        
        for video_path in video_files:
            video_contacts = process_single_video(video_path, model, hands, output_file)
            if video_contacts:
                all_contacts.append((os.path.basename(video_path), video_contacts))
        
        # 寫入總結
        total_time = time.time() - total_start_time
        output_file.write("\n\n# 總結\n")
        output_file.write(f"處理了 {len(video_files)} 個影片\n")
        output_file.write(f"總處理時間: {total_time:.2f} 秒\n")
    
    # 釋放資源
    hands.close()
    print(f"所有影片處理完成，總耗時: {total_time:.2f} 秒")
    print(f"結果已儲存至: {output_txt_path}")

if __name__ == "__main__":
    # 設定影片資料夾路徑
    videos_folder = "C:\\Users\\jerry\\program\\graduateproject\\20250522-臨床技術(一)-無菌抽藥-粉劑\\1"
    
    # 設定輸出文字檔路徑
    output_file = "contact_records.txt"
    
    # 設定模型路徑
    model_path = "yolo_v3.pt"
    
    # 處理資料夾中的所有影片
    process_video_folder(videos_folder, output_file, model_path)