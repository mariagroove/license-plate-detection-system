import argparse
import os
import CaptureFrame_Process
import numpy
import Recognize
import Localization 
import cv2


# define the required arguments: video path(file_path), sample frequency(second), saving path for final result table
# for more information of 'argparse' module, see https://docs.python.org/3/library/argparse.html
def get_args():
	parser = argparse.ArgumentParser()
	parser.add_argument('--test_data', type=str, default='dataset/CharacterTrainFrames')
	parser.add_argument('--some_data', type=str, default='dataset/TrainingFramesResults')
	parser.add_argument('--file_path_frames', type=str, default='dataset/TestFramesLocalized')
	parser.add_argument('--file_path', type=str, default='dataset/dummytestvideo.avi')
	parser.add_argument('--output_path', type=str, default='dataset/Output.csv')
	parser.add_argument('--sample_frequency', type=int, default=1)
	args = parser.parse_args()
	return args

# Our evaluation
def evaluation(test_data):
	CaptureFrame_Process.localization_evaluation(test_data)


# In this file, you need to pass three arguments into CaptureFrame_Process function.
if __name__ == '__main__':
	args = get_args()
	if args.output_path is None:
		output_path = os.getcwd()
	else:
		output_path = args.output_path
	some_data = args.some_data
	test_data = args.test_data
	file_path_frames = args.file_path_frames
	file_path = args.file_path
	sample_frequency = args.sample_frequency
	#evaluation(test_data)
	#CaptureFrame_Process.extract_plates(some_data)
	#CaptureFrame_Process.capture_training_folder(file_path_frames)
	#CaptureFrame_Process.CaptureFrame_Process(file_path, 1/12, output_path)
	#Recognize.recognize(test_data)

