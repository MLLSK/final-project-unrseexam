import cv2
import os
import re
import numpy as np
import time

# --- Configuration ---
LOG_FILE = 'prediction_log.txt'
SOURCE_VIDEO = 'C:\\Users\\jerry\\program\\graduateproject\\20250522-臨床技術(一)-無菌抽藥-粉劑\\1\\20250522_王妤糅.mp4'
OUTPUT_VIDEO_SUFFIX = '_annotated.mp4'

# --- Colors (BGR) ---
COLOR_RED = (0, 0, 255)
COLOR_GREEN = (0, 255, 0)
COLOR_WHITE = (255, 255, 255)

# --- Font and Position Settings ---
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.7
FONT_THICKNESS = 2
TEXT_START_X = 20
TEXT_START_Y = 40
TEXT_Y_SPACING = 40

# --- Custom Step Order ---
# The order of steps to be displayed on the video, from top to bottom.
STEP_ORDER = [
    'open_vial',
    'disinfect',
    'open_needle_package',
    'extract_saline',
    'click_needle',
    'vial_insert_saline',
    'rotate_vial',
    'extract_vial',
    'give_medication'
]

def parse_log(log_path):
    """
    Parses the log file to find the frame number with the highest confidence score for each step_name.

    Args:
        log_path (str): Path to prediction_log.txt.

    Returns:
        tuple: (
            dict: {step_name: highest_confidence_frame},
            list: [all unique step_names found in the log]
        )
        Returns (None, None) if the file is not found or cannot be parsed.
    """
    if not os.path.exists(log_path):
        print(f"Error: Log file '{log_path}' not found.")
        return None, None

    highest_confidence_frames = {}
    step_scores = {}
    all_steps_found = []
    current_step = None

    line_regex = re.compile(r".*_frame_(\d+)\.mp4.*Confidence: ([\d\.]+)")

    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('--- Action:'):
                current_step = line.replace('--- Action:', '').replace('---', '').strip()
                if current_step not in all_steps_found:
                    all_steps_found.append(current_step)
                if current_step not in step_scores:
                    step_scores[current_step] = {'score': -1.0, 'frame': -1}
            elif 'Confidence:' in line and current_step:
                match = line_regex.search(line)
                if match:
                    frame_number = int(match.group(1))
                    confidence = float(match.group(2))
                    
                    if confidence > step_scores[current_step]['score']:
                        step_scores[current_step]['score'] = confidence
                        step_scores[current_step]['frame'] = frame_number

    for step, data in step_scores.items():
        if data['frame'] != -1:
            highest_confidence_frames[step] = data['frame']
            
    return highest_confidence_frames, all_steps_found

def annotate_video(source_path, output_path, high_confidence_frames, steps_to_draw):
    """
    Annotates the video based on the parsed log data.

    Args:
        source_path (str): Path to the source video.
        output_path (str): Path to the output video.
        high_confidence_frames (dict): Dictionary containing the trigger frame for each step.
        steps_to_draw (list): The ordered list of step names to draw.
    """
    if not os.path.exists(source_path):
        print(f"Error: Source video '{source_path}' not found.")
        return

    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file '{source_path}'.")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    print(f"Processing video '{source_path}'...")

    frame_count = 0
    step_colors = {step: COLOR_RED for step in steps_to_draw}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % 100 == 0:
            print(frame_count)

        overlay = frame.copy()
        text_bg_height = TEXT_START_Y + len(steps_to_draw) * TEXT_Y_SPACING
        cv2.rectangle(overlay, (0, 0), (frame_width, text_bg_height), (0, 0, 0), -1)
        alpha = 0.4
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        for step_name in steps_to_draw:
            trigger_frame = high_confidence_frames.get(step_name, -1)
            if trigger_frame != -1 and frame_count >= trigger_frame:
                step_colors[step_name] = COLOR_GREEN

        for i, step_name in enumerate(steps_to_draw):
            y_pos = TEXT_START_Y + i * TEXT_Y_SPACING
            color = step_colors[step_name]
            cv2.putText(frame, step_name, (TEXT_START_X, y_pos), FONT, FONT_SCALE, color, FONT_THICKNESS)

        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Video processing complete! Saved to '{output_path}'.")

def main():
    """Main function"""
    print("--- Starting Video Annotation Script ---")
    
    # 1. Parse the log file
    high_confidence_frames, all_steps_from_log = parse_log(LOG_FILE)

    if high_confidence_frames is None or all_steps_from_log is None:
        print("Script terminated due to log parsing error.")
        return

    # 2. Filter and sort the steps based on the desired order
    steps_to_draw = [step for step in STEP_ORDER if step in all_steps_from_log]

    print("\nParsed highest confidence frames from log (ordered for display):")
    for step in steps_to_draw:
        frame = high_confidence_frames.get(step, 'N/A')
        print(f"  - {step}: Frame {frame}")
    
    # 3. Prepare output path and process the video
    video_name, video_ext = os.path.splitext(SOURCE_VIDEO)
    output_video_path = f"{video_name}{OUTPUT_VIDEO_SUFFIX}"
    
    print(f"\nPreparing to annotate video...")
    print(f"  - Source: {SOURCE_VIDEO}")
    print(f"  - Output: {output_video_path}")

    annotate_video(SOURCE_VIDEO, output_video_path, high_confidence_frames, steps_to_draw)
    
    print("\n--- Script execution finished ---")

if __name__ == '__main__':
    start_time = time.time()
    main()
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")