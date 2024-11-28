import cv2
import os
import pandas as pd
import Localization
import Recognize
import numpy as np

def capture_training_folder(file_path):

    for file_name in os.listdir(file_path):
        frame_path = os.path.join(file_path, file_name)
        frame = cv2.imread(frame_path)
        filtered_img = Localization.plate_detection(frame)
        name = "dataset/TrainingFramesResults/" + file_name
        cv2.imwrite(name, filtered_img)
        
def localization_evaluation(test_data):
    # Path of test results
    test_results = 'dataset/TestFramesOurCropped'
    # Loop through test images to localize them as well was through expected results for comparison
    for test_img, expected_img in zip(os.listdir(test_data), os.listdir(test_results)):
            # Make path for test data and test results
            test_data_img = os.path.join(test_data, test_img)
            test_true_result = os.path.join(test_results, expected_img)

            # Read frame & filter it
            frame = cv2.imread(test_data_img)
            expected_result = cv2.imread(test_true_result)
            filtered_img = Localization.plate_detection(frame)

            # Binarize both images
            filtered_gray = cv2.cvtColor(filtered_img, cv2.COLOR_BGR2GRAY)
            expected_gray = cv2.cvtColor(expected_result, cv2.COLOR_BGR2GRAY)
            frame_binary = (filtered_gray > 0).astype(np.uint8)
            expected_binary = (expected_gray > 0).astype(np.uint8)

            # Xor images and print score (wrong pixels) for each image
            score = cv2.bitwise_xor(frame_binary, expected_binary)
            print(np.sum(score))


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
    while video.isOpened():
        bool, frame = video.read() # Boolean is true when frame is captured correctly
        if bool:
            if frameCount % interval == 0:
                # TODO: Implement actual algorithms for Localizing Plates
                img = Localization.plate_detection(frame) # I guess we have to put this in the loop and call it on each
                # frame with our sampling frequency
                name = "dataset/TestFrames/frame%d.jpg"%frameCount # Save frames with frame number
                cv2.imwrite(name, img)
            frameCount += 1
        else: # If bool is false that means video ended to finish video and leave loop
            video.release() 
            break

    frame = None


    # TODO: Implement actual algorithms for Recognizing Characters

    output = open(save_path, "w")
    output.write("License plate,Frame no.,Timestamp(seconds)\n")

    # TODO: REMOVE THESE (below) and write the actual values in `output`
    output.write("XS-NB-23,34,1.822\n")
    # output.write("YOUR,STUFF,HERE\n")
    # TODO: REMOVE THESE (above) and write the actual values in `output`

    pass

