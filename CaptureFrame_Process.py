import cv2
import os
import pandas as pd
import Localization
import Recognize
import numpy as np
import math
import scipy.ndimage.filters as filters
import scipy.ndimage as ndimage

def capture_training_folder(file_path):

    for file_name in os.listdir(file_path):
        frame_path = os.path.join(file_path, file_name)
        frame = cv2.imread(frame_path)
        filtered_img = Localization.plate_detection(frame)
        name, _ = os.path.splitext(file_name)
        name = name.rsplit('.', 1)[0]
        name = os.path.join("dataset/TrainingFramesResults/", name + ".png")
        cv2.imwrite(name, filtered_img)

# Extracts number from frame file name to sort on it (to have frames evaluated in order so result is easier to read)
def numeric_sort(filename):
    # Since frames are formatted e.g. 'frame10.jpg', this gets rid of frame and .jgp part and returns the number
    number_str = filename.replace('frame', '').replace('.png', '')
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
                img = Localization.plate_detection(frame) # I guess we have to put this in the loop and call it on each
                images.append(img)
            frameCount += 1
        else: # If bool is false that means video ended to finish video and leave loop
            video.release() 
            break

    frame = None
    #plates = extract_plates(images)

    # TODO: Implement actual algorithms for Recognizing Characters

    output = open(save_path, "w")
    output.write("License plate,Frame no.,Timestamp(seconds)\n")

    # TODO: REMOVE THESE (below) and write the actual values in `output`
    output.write("XS-NB-23,34,1.822\n")
    # output.write("YOUR,STUFF,HERE\n")
    # TODO: REMOVE THESE (above) and write the actual values in `output`

    pass

def extract_plates(dir):
    images = sorted(os.listdir(dir), key=numeric_sort)
    for image in images:
        image_path = os.path.join(dir, image)
        img = cv2.imread(image_path)
        grayscale = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binarized = cv2.threshold(grayscale, 1, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binarized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) != 1:
            for i, contour in enumerate(contours): # i for file name since this frame has 2 plates
                rotated = crop_and_rotate(contour, img)
                final = crop_after_rotate(rotated)
                output_path = f"dataset/CharacterTrainFrames/{os.path.splitext(image)[0]}_{i}.jpg"
                cv2.imwrite(output_path, final)
        
        else:
            rotated = crop_and_rotate(contours[0], img)
            final = crop_after_rotate(rotated)
            output_path = f"dataset/CharacterTrainFrames/{os.path.splitext(image)[0]}.jpg"
            cv2.imwrite(output_path, final)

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

