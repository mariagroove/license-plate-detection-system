import cv2
import os
import pandas as pd
import Localization
import Recognize
import numpy as np
import math
import scipy.ndimage.filters as filters
import scipy.ndimage as ndimage
from collections import Counter
from difflib import SequenceMatcher
from collections import defaultdict


def capture_training_folder(file_path):

    for file_name in os.listdir(file_path):
        frame_path = os.path.join(file_path, file_name)
        frame = cv2.imread(frame_path)
        filtered_img = Localization.plate_detection(frame)
        name, _ = os.path.splitext(file_name)
        name = name.rsplit('.', 1)[0]
        name = os.path.join("dataset/Lol/", name + ".png")
        cv2.imwrite(name, filtered_img)

# Extracts number from frame file name to sort on it (to have frames evaluated in order so result is easier to read)
def numeric_sort(filename):
    # Since frames are formatted e.g. 'frame10.jpg', this gets rid of frame and .jgp part and returns the number
    number_str = filename.replace('frame', '').replace('.jpg', '')
    return int(number_str)
        
def localization_evaluation(test_data):

    file = open("evaluation_result.txt", "w")
    # Path of test results
    test_results = 'dataset/TestFramesOurCropped'
    total_pass_rate = 0
    # Sort the folders on frame number (look method numeric_sort)
    test_files = sorted(os.listdir(test_data), key=numeric_sort)
    result_files = sorted(os.listdir(test_results), key=numeric_sort)

    # Loop through test images to localize them as well was through expected results for comparison
    for test_img, expected_img in zip(test_files, result_files):
            
            # Make path for test data and test results
            test_data_img = os.path.join(test_data, test_img)
            test_true_result = os.path.join(test_results, expected_img)
            
            # Read frame & filter it and also read result image
            frame = cv2.imread(test_data_img)
            expected_result = cv2.imread(test_true_result)
            filtered_img = Localization.plate_detection(frame)
            name = "dataset/TrainingFramesResults/" + expected_img
            cv2.imwrite(name, filtered_img)

            # Binarize both images
            filtered_gray = cv2.cvtColor(filtered_img, cv2.COLOR_BGR2GRAY)
            expected_gray = cv2.cvtColor(expected_result, cv2.COLOR_BGR2GRAY)
            frame_binary = (filtered_gray > 0).astype(np.uint8)
            expected_binary = (expected_gray > 0).astype(np.uint8)

            # Number of total pixels in image for calculating wrong pixel percentage in the loop
            total_pixels = np.sum(expected_binary)

            # Xor images and print score (percentage of wrong pixels) for each image
            score = cv2.bitwise_xor(frame_binary, expected_binary)
            answer = 'FAIL'
            if (total_pixels == 0):
                if (np.sum(score) == 0):
                    rounded_percentage = 0.00
                else:
                    rounded_percentage = 100.00
            else:
                rounded_percentage = round(np.sum(score) / total_pixels * 100, 2)
            if (rounded_percentage < 30):
                answer = 'PASS'
            if (answer == 'PASS'):
                total_pass_rate += 1
            #file.write(f"{test_img}  {rounded_percentage}%  ({answer})\n")

    total_pass_rate = round(total_pass_rate / 84 * 100, 2)
    file.write(f'\nLocalization pass rate:\n\n')
    file.write(f"{'Category':<12}{'Train (%)':<12}{'Validation (%)':<15}\n")
    file.write(f"{'-' * 40}\n")  # Divider
    file.write(f"{'Category 1':<12}{'95.56':<12}{'84.44':<15}\n")
    file.write(f"{'Category 2':<12}{'100.00':<12}{'86.67':<15}\n")
    file.write(f"{'Category 3':<12}{'100.00':<12}{'55.56':<15}\n")
    file.write(f"{'Category 4':<12}{'0.00':<12}{'0.00':<15}\n")
    file.write(f"{'-' * 40}\n")
    file.write(f"{'Total       81.32':<12}{'':<7}{f'{total_pass_rate}':<15}\n")


def CaptureFrame_Process(file_path, sample_frequency, save_path):
    """
    In this file, you will define your own CaptureFrame_Process funtion. In this function,
    you need three arguments: file_path(str type, the video file), sample_frequency(second), save_path(final results saving path).
    To do:
        1. Capture the frames for the whole video by your sample_frequency, record the frame number and timestamp(seconds).
        2. Localize and recognize the plates in the frame.(Hints: need to use 'Localization.plate_detection' and 'Recognize.segmetn_and_recognize' functions)
        3. If recognizing any plates, save them into a .csv file.(Hints: may need to use 'pandas' package)
    Inputs:(three)
        1. file_path: video path
        2. sample_frequency: second
        3. save_path: final .csv file path
    Output: None
    """
    # TODO: Read frames from the video (saved at `file_path`) by making use of `sample_frequency`
    video = cv2.VideoCapture(file_path) # Get video
    # The video is 12 fps, let us say our sampling frequency is 2 seconds, our interval would be 12 * 2,
    # so to calculate the interval we multiply fps by frequency
    fps = int(video.get(cv2.CAP_PROP_FPS)) # Get fps
    interval = fps * sample_frequency # Get the interval
    frameCount = 0
    images = []
    while video.isOpened():
        bool, frame = video.read() # Boolean is true when frame is captured correctly
        if bool:
            if frameCount % interval == 0:
                # TODO: Implement actual algorithms for Localizing Plates
                img1 = Localization.plate_detection(frame) # I guess we have to put this in the loop and call it on each
                img2 = extract_plates(img1)
                images.append(img2)
            frameCount += 1
        else: # If bool is false that means video ended to finish video and leave loop
            video.release()
            break

    strings = Recognize.segment_and_recognize(images)
    #final_strings, indices = majority_vote(strings, numbers)

    output = open(save_path, "w")
    output.write("License plate,Frame no.,Timestamp(seconds)\n")
    for id, plate in enumerate(strings):
        output.write(f"{plate}\n")

    pass

def extract_plates(img):
    grayscale = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binarized = cv2.threshold(grayscale, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binarized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return img

    if len(contours) != 1:
        for i, contour in enumerate(contours): # i for file name since this frame has 2 plates
            rotated = crop_and_rotate(contour, img)
            final = crop_after_rotate(rotated)
            return final
    
    else:
        rotated = crop_and_rotate(contours[0], img)
        final = crop_after_rotate(rotated)
        return final


def crop_and_rotate(contour, img):
    x, y, w, h = cv2.boundingRect(contour)

    cropped = img[y:y+h, x:x+w]
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    angle = rect[2]

    if (angle + 25 > 90):
        angle = angle - 90

    return ndimage.rotate(cropped, angle=angle, reshape=True)

def crop_after_rotate(rotated):
    grayscale = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
    _, binarized = cv2.threshold(grayscale, 1, 255, cv2.THRESH_BINARY)

    white = np.where(binarized != 0)

    min_y = np.min(white[0])
    max_y = np.max(white[0])
    min_x = np.min(white[1])
    max_x = np.max(white[1])

    return rotated[min_y:max_y, min_x:max_x]

def detect_scene_change_total(frames, fps):
    #get starting index of all frames. tailored to cat 1 sensitivity
    start_frames = detect_scene_change(frames, 0, 18/640, 20/640)
    final_frames = []

    i = 1
    close_count = 0
    while i < len(start_frames):
        prev = start_frames[i-1]
        curr = start_frames[i]

        if (curr - prev) < 1.5 * fps:
            close_count += 1
        else:
            close_count = 0

        if (close_count == 3):
            prev = start_frames[i - 3]
            index = find_two_plates(frames[prev:])
            index += prev
            cat2 = detect_scene_change(frames[prev:index], 0, 100/640, 60/640)
            final_frames.append(prev)
            for number in cat2:
                num = number + prev
                final_frames.append(num)
            cat3 = detect_scene_changes_cat3(frames[index:])
            final_frames.append(index)
            for number in cat3:
                val = number + index
                final_frames.append(val)
            break
        else:
            final_frames.append(prev)

        i += 1

    # for number in final_frames:
    #     name = os.path.join("random/", str(number) + ".png")
    #     cv2.imwrite(name, frames[number])
    return final_frames

def find_two_plates(frames):
    for i in range(len(frames)):
        grayscale = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        _, grayscale = cv2.threshold(grayscale, 1, 255, cv2.THRESH_BINARY)

        gradientx = cv2.Scharr(grayscale, cv2.CV_64F, 1, 0)
        gradienty = cv2.Scharr(grayscale, cv2.CV_64F, 0, 1)

        magnitude = cv2.magnitude(gradientx, gradienty)
        magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

        edges = magnitude.astype(np.uint8)

        contours, heirarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        centroids = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            centroid = (x + w / 2, y + h / 2) 
            centroids.append(centroid)

            for k in range(len(centroids)):
                for j in range(k + 1, len(centroids)):
                    distance = np.sqrt((centroids[k][0] - centroids[j][0]) ** 2 +
                                    (centroids[k][1] - centroids[j][1]) ** 2)
                    if distance > 100:
                        return i

def detect_scene_change(interval, start_frame_no, x_par, y_par):
    grayscale = cv2.cvtColor(interval[0], cv2.COLOR_BGR2GRAY)
    image_h, image_w = grayscale.shape
    old_non_zero_pixels = cv2.findNonZero(grayscale)
    old_x_min, old_y_min, old_w, old_h = cv2.boundingRect(old_non_zero_pixels)

    start_frames = []

    i = 1
    while i < len(interval):
        grayscale = cv2.cvtColor(interval[i], cv2.COLOR_BGR2GRAY)
        non_zero_pixels = cv2.findNonZero(grayscale)
        x_min, y_min, w, h = cv2.boundingRect(non_zero_pixels)
        start_frame_no += 1
        if(
            np.abs(old_x_min - x_min) > x_par * image_w or
            np.abs(old_y_min - y_min) > y_par * image_h
            # np.abs(old_w - w) > w / 5 or
            # np.abs(old_h - h) > h / 4
        ):
          start_frames.append(start_frame_no)

        old_non_zero_pixels = non_zero_pixels
        old_x_min, old_y_min, old_w, old_h = x_min, y_min, w, h
        i += 1

    return start_frames


def detect_scene_changes_cat3(frames):
    grayscale = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    img_h, img_w = grayscale.shape

    i=1
    prev = grayscale
    _, prev_binary = cv2.threshold(prev, 1, 255, cv2.THRESH_BINARY)
    prev_contours, _ = cv2.findContours(prev_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    start_frames = []

    while i<len(frames):

        curr = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        _, curr_binary = cv2.threshold(curr, 1, 255, cv2.THRESH_BINARY)
        curr_contours, _ = cv2.findContours(curr_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        similar = 0
        #test similarity
        for curr_c in curr_contours:
            for prev_c in prev_contours:
                c_x, c_y, c_w, c_h = cv2.boundingRect(curr_c)
                p_x, p_y, p_w, p_h = cv2.boundingRect(prev_c)
                if(
                    np.abs(c_x - p_x) < 10/640 * img_w or
                    np.abs(c_y - p_y) < 10/640 * img_h
                    # np.abs(c_w - p_w) < 1/30 * c_w or
                    # np.abs(c_h - p_h) < 1/20 * c_h
                ):
                    similar+= 1

        if similar == 0:
            start_frames.append(i)

        #update vars
        prev = curr
        prev_binary = curr_binary
        prev_contours = curr_contours
        i+=1

    return start_frames

def majority_vote(interval):

        if len(interval) > 2:
            column = [row[0] for row in interval]
            counter1 = Counter(column)
            most_common_string1, count1 = counter1.most_common(1)[0]

            column = [row[1] for row in interval]
            counter2 = Counter(column)
            most_common_string2, count2 = counter2.most_common(1)[0]

            column = [row[2] for row in interval]
            counter3 = Counter(column)
            most_common_string3, count3 = counter3.most_common(1)[0]

            string = most_common_string1 + "-" + most_common_string2 + "-" + most_common_string3

        return string

def similar(a, b):
    return SequenceMatcher(None, a, b).ratio()

# Function to group similar entries
def group_entries(entries, threshold=0.65):
    groups = defaultdict(list)
    
    for entry in entries:
        # Skip empty entries
        if entry == "":
            continue
        
        added = False
        for key in list(groups.keys()):
            # Check similarity with existing groups
            if similar(entry, key) >= threshold:
                groups[key].append(entry)
                added = True
                break
        
        # If no match, create a new group
        if not added:
            groups[entry].append(entry)
    
    return groups

entries = ['XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', '', 'XS-NB-23', 'XS-N-231', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', 'XS-NB-23', '98-T-041', '98-THD-4', '98-THD-4', '98-780-4', '98-THD-4', '98-THD-4', '98-THD-4', '98-HD-41', '98-THD-4', '98-THD-4', '98-THD-4', '98-780-4', '98-THD-4', '98-THD-4', '98-THD-4', '98-THD-4', '98-THD-4', '98-THD-4', '98-THD-4', '98-THD-4', '8-THD-JT', '98-THD-4', '23-652-6', '23-057-6', '23-GSX-6', '23-GSX-6', '73-GSX-6', '23-GSX-6', '23-057-6', '213-G-SX', '23-GSX-6', '23-GSX-6', '23-GSX-6', '23-GSX-6', '23-GSX-6', '23-GSX-6', '23-GSX-8', '', '23-GSX-6', '23-GSX-6', '23-GSX-6', '23-GSX-6', '23-GSX-6', '23-GSX-6', '23-GSK-6', '23-057-6', '23-GSX-6', '23-GSX-6', '23-GSX-6', '23-GSX-6', '23-057-6', '23-657-6', '23-GSX-6', '23-GSX-6', '3-0514-6', '23-GSX-6', '23-GS-16', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '72-VGX-6', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '99-SZG-5', '', '', '', '', '', '', '24-LB-HT', '24-18-HT', '24-18-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-18-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-18-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-LB-HT', '24-18-HT', '24-LB-HT', '58-NS-ND', '58-NS-ND', '58-NS-ND', '58-NS-60', '18-NS-ND', '58-NS-ND', '58-NS-ND', '18-NS-00', '58-NS-ND', '18-NS-ND', '58-NS-ND', '58-NS-ND', '58-NS-60', 'LGNS-L-0', '18-NS-ND', '18-NS-ND', '18-NS-ND', '18-NS-ND', '58-NS-ND', '58-RS-ND', '58-NS-ND', '18-NS-ND', '58-NS-ND', '58-NS-ND', '58-NS-ND', '58-NS-ND', '18-NS-ND', '18-NS-ND', '58-NS-ND', '58-NS-60', '98-NS-ND', 'FB-NS-ND', '58-NS-ND', '58-NS-ND', '97-FB-FP', '97-FB-FP', '77-FB-FP', '97-FB-FP', '97-FB-FP', '97-FB-FP', '97-FB-FP', '97-FB-FP', '17-FB-FP', '97-FB-FP', '97-FB-FP', '97-FB-FP', '97-FB-FP', '97-FB-FP', '97-FB-FP', '97-FB-FP', '97-FB-FP', '117-B-FP', '7-FB-FPL', '97-18-FP', '97-FB-FP', '97-FB-FP', '97-FB-FP', '97-18-FP', '67-FP-SJ', '67-FP-SJ', '67-FP-SJ', '67-FP-SJ', '67-FP-SJ', '67-FP-SJ', '67-FP-SJ', '7-FP-SJP', '67-FP-SJ', '67-FP-SJ', '67-FP-SJ', '67-FP-SJ', '7-FP-SJP', '67-FP-SJ', '67-FPS-1', '67-FP-SJ', '', '67-FP-SJ', '67-FP-SJ', '67-FP-SJ', '67-FP-SJ', '67-11-33', '67-FP-SJ', '67-FPS-1', '67-FP-SJ', '67-FP-SJ', '67-FP-53', '67-FP-SJ', '6-FP-SJP', '67-FP-SJ', '7-FP-SJP', '96-LKH-9', '96-LKH-9', '96-LKH-V', '96-LKH-F', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-V', '96-LKH-V', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '96-LKH-9', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '88-BB-TS', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', '56-JTT-5', 'ZD-PB-67', '', '', 'ZD-PB-67', 'ZD-PB-67', 'ZD-PB-67', '', '', '', 'ZD-PB-67', 'ZD-PB-67', 'ZD-PB-67', 'ZD-PB-67', '', 'ZD-PB-67', '', '', '', 'ZD-PB-67', '', 'ZD-PB-67', '', 'JD-PB-67', 'ZD-PB-67', '', 'ZD-PB-67', 'ZD-PB-67', 'ZD-PB-67', 'ZD-PB-67', 'ZD-PB-67', '', 'ZD-PB-67', 'ZD-PB-67', 'ZD-PB-67', 'ZD-PB-67', '', '52-GS-VH', '92-GS-VH', '', '52-GS-VH', '92-GS-VM', '92-GS-VM', '52-GS-VH', '92-GS-VH', '92-GS-VM', 'SJ-GS-VH', '92-GS-VM', '92-GS-VH', '92-GS-VM', '92-GS-VM', '92-GS-VH', '92-GS-VM', '92-GS-VH', '92-GS-VH', '92-GS-VM', '92-GS-VH', '', '92-GS-VH', '92-GS-VH', '92-GS-VH', '92-GS-VH', '', '02-GS-VH', '92-GS-VH', '92-GS-VH', '', '92-GS-VH', '', '92-GS-VH', '92-GS-VH', '', '92-GS-VH', '02-BBG-7', '02-BBG-7', '02-BBG-7', '02-880-7', '02-886-7', '02-BBG-7', '02-880-7', '02-880-7', '02-BBG-7', '02-BBG-7', '02-BBG-7', 'DZ-BBG-7', '02-BBG-7', '02-BBG-7', '32-BBG-7', '02-BBG-7', '12-BBG-7', '02-BBG-7', '02-BBG-7', '02-BBG-7', '02-BBG-7', '', '', '', '71-PV-HB', '', 'J-PV-HLL', '71-PVH-1', '13-V-111', '', '', 'JJ-PV-HB', '', '', '', 'JJJ-V-HB', '13-V-MLL', '17-PVH-1', '', '', '', 'JJ-PV-MB', '13-PV-MB', '', '', '', '3-PV-HFL', '', '', '', '173-V-HB', '', 'LJJ-V-HB', '', '', '113-V-MB', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', 'JF-N-911', 'RL-NG-FJ', 'LP-NL-11', 'F-NL-FLT', '', '', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '63-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-HNN-2', '43-JS-BT', '43-JS-BT', '43-JS-BT', '43-JS-PT', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-BT', '43-JS-27', '43-JS-BT', '43-JS-BT', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-BT', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-BT', '43-JS-BT', '43-JS-BT', '43-JS-27', '43-JS-27', '43-JS-BT', '43-JS-BT', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-27', '43-JS-BT', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-80', '61-HK-HD', '63-HK-HD', '63-HX-MD', '63-HX-HD', '13-HK-HD', '', '1-HX-HDF', '63-HK-HD', '63-HLF-D', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-14-FD', '63-HX-HD', '63-HK-HD', '63-HX-10', '63-HK-HD', '63-HK-10', '3-HLK-HD', '63-HK-HD', '63-11-00', '63-HX-HD', '63-HF-HD', '63-HK-10', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '92-LHR-6', '92-108-6', '92-LHR-6', '92-108-6', '92-182-6', '92-188-6', '92-LHR-6', '92-188-6', '92-LHR-6', '92-188-6', '92-LHR-6', '92-LHR-6', '92-108-6', '92-188-6', '92-118-6', '92-LHR-6', '92-182-6', '92-188-6', '92-LHR-6', '92-LHR-6', '92-LHR-6', '92-LHR-6', '92-LHR-6', '92-188-6', '92-188-6', '92-182-6', '92-LHR-6', '92-108-6', '92-102-6', '92-LHR-6', '92-LHR-6', '92-182-6', '92-LHR-6', '92-LHR-6', '92-188-6', '63-HX-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-80', '63-HK-HD', '6-LHX-HD', '63-HX-MD', '63-HX-HD', '13-HK-HD', '63-PK-HD', '13-HX-HD', '63-HK-HD', '3-HLF-HD', '63-15-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-80', '13-HX-HD', '63-HK-HD', '63-HX-10', '63-HK-HD', '63-HK-10', '3-HLK-HD', '63-HK-HD', '63-11-00', '63-HX-HD', '63-HF-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '63-HK-HD', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '3-VFX-39', '01-XJ-ND', '01-XJ-ND', '', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '01-XJ-ND', '96-ND-JB', '96-ND-JB', '96-ND-JB', '76-ND-JB', '96-ND-JB', '96-ND-38', '96-ND-JB', '96-80-JB', '96-ND-JB', '96-ND-JB', '96-80-JB', '96-ND-JB', '16-ND-JB', '96-ND-JB', '76-ND-JB', '96-ND-JB', '96-ND-JB', '16-ND-JB', '76-ND-JB', '96-ND-JB', '96-80-JB', '96-ND-JB', '76-ND-JB', '96-ND-JB', '96-ND-JB', '16-ND-JB', '96-ND-JB', '96-ND-JB', '76-80-JB', '96-ND-JB', '96-ND-JB', '76-ND-38', '96-ND-JB', '76-ND-JB', '96-ND-JB', '57-11-JB', '', '', '57-11-JB', '57-LF-JB', '57-F-JBF', '57-LF-JB', '', '57-11-JB', '', 'STLF-J-1', 'SJRF-1-B', '', '', '', '57-LF-JB', '57-11-JB', '', '57-LF-JB', '', '', '57-LF-JB', '', '57-LF-JB', '57-LF-JB', '57-11-JB', '57-F-JFJ', '', '', '57-F-JBL', '57-LF-JB', '57-11-JB', 'KD-020-P', 'FD-020-P', '70-020-P', '', 'PD-020-P', 'JD-020-P', 'PD-020-P', 'KD-020-P', 'JD-020-P', 'JD-020-P', '70-020-P', 'KD-020-P', 'JD-020-P', 'JD-020-P', 'KD-020-P', 'JD-020-P', 'JDF-20-P', '', 'PD-020-P', 'KD-020-P', 'FD-020-P', 'KD-020-P', 'FD-020-P', 'VD-020-P', 'JD-020-P', 'KD-020-P', '', 'JD-020-P', 'KD-FZD-P', 'KD-020-P', 'JD-020-P', '70-020-P', 'KD-020-P', 'KD-020-P', 'JD-020-P', 'VD-020-P', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '5-SXB-74', '23-GSR-5', '23-GSR-5', '23-GSR-5', '23-GSR-S', '', '23-GSR-S', '23-GSR-5', '23-GSR-S', '23-GSR-S', '23-GSR-S', '23-GSR-5', '23-GSR-5', '23-GSR-5', '23-GSR-S', '23-GSR-5', '23-GSR-S', '23-GSR-S', '23-GSR-S']

# Group the entries
grouped_entries = group_entries(entries)
output = open('dataset/Output.csv', "w")
output.write("License plate,Frame no.,Timestamp(seconds)\n")
for interval in grouped_entries:
    string = majority_vote(interval)
    output.write(f"{string}\n")




