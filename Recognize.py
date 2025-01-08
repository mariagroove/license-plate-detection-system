import math

import cv2
import numpy as np
import os
import CaptureFrame_Process

from IPython.core.display import Math


def segment_and_recognize(plate_images):
	"""
	In this file, you will define your own segment_and_recognize function.
	To do:
		1. Segment the plates character by character
		2. Compute the distances between character images and reference character images(in the folder of 'SameSizeLetters' and 'SameSizeNumbers')
		3. Recognize the character by comparing the distances
	Inputs:(One)
		1. plate_imgs: cropped plate images by Localization.plate_detection function
		type: list, each element in 'plate_imgs' is the cropped image(Numpy array)
	Outputs:(One)
		1. recognized_plates: recognized plate characters
		type: list, each element in recognized_plates is a list of string(Hints: the element may be None type)
	Hints:
		You may need to define other functions.
	"""
	recognized_plates = []

	#loop through plates
	for plate in plate_images:
		characters, morphed, dashes = segment(plate)

		char_info = []
		#loop through characters
		for character in characters:
			# if character == "DASH":
			# 	char_info.append("DASH")
			# 	continue
			resized_char = resize(character)
			min_char_letter, min_char_number, min_score_letter, min_score_number = characterize(resized_char)
			char_info.append([min_char_letter[0], min_char_number[0], min_score_letter, min_score_number])

		result = ""
		#check if letter or number
		for i in range(len(char_info)):
			# if char_info[i] == "DASH":
			# 	charType = ""
			# 	continue
			if i == dashes[0] or i == dashes[1]:
				result = result + "-"
			#TODO: implement alg to check whether should be letter or number based on neighbors
			if char_info[i][2] > char_info[i][3]:
				result = result + char_info[i][1]
			else:
				result = result + char_info[i][0]

		# sequences = result.split('-')
		# min_score = float('inf')
		# is_number = [True, True, True]
		# score = [0, 0, 0]
		# index = 0
		# for i, seg in enumerate(sequences):
		# 	min_score = float('inf')
		# 	for char in seg:
		# 			if min_score > min(char_info[i][2], char_info[i][3]):
		# 				min_score =  min(char_info[i][2], char_info[i][3])
		# 				if (char_info[i][2] < char_info[i][3]):
		# 					is_number[i] = False
		# 					score[i] = char_info[i][2]
		# 				else:
		# 					is_number[i] = True 
		# 					score[i] = char_info[i][3]
		# 			index += 1

		# index1 = np.argmin(score)
		# score[index1] = float('inf')
		# index2 = np.argmin(score)

		# if (is_number[index1] == is_number[index2]):
		# 	for i in range(3):
		# 		if i == index1 or i == index2:
		# 			continue
		# 		else:
		# 			is_number[i] = not is_number[index1]

	
		# is_number = False
		# index = 0
		# for i in range(len(char_info)):
		# 	if min(char_info[i][2], char_info[i][3]) < min_score:
		# 		min_score = (min(char_info[i][2], char_info[i][3]))
		# 		if (char_info[i][2] < char_info[i][3]):
		# 			is_number = False 
		# 			index = i
		# 		else:
		# 			is_number = True 
		# 			index = i

		# s = min(dashes)
		# b = max(dashes)
		# number = []
		# if (b > i >= s):
		# 	number = [not is_number, is_number, not is_number]
		# else:
		# 	number = [is_number, not is_number, is_number]
		
		# result = ""
		# total_index = 0
		# for i, seq in enumerate(sequences):
		# 	if is_number[i] is True:
		# 		for char in seq:
		# 			result += char_info[total_index][1]
		# 			total_index += 1
		# 	else:
		# 		for char in seq:
		# 			result += char_info[total_index][0]
		# 			total_index += 1
			
		
		# final = ""
		# for i in range(len(result)):
		# 	if i == dashes[0] or i == dashes[1]:
		# 		final += '-'
		# 	final += result[i]

		recognized_plates.append(result)

				# total_index = 0
		# number = []
		# for seq in sequences:
		# 	is_number = False
		# 	for char in seq:
		# 		if char_info[total_index][2] > char_info[total_index][3]:
		# 			is_number = True
		# 		total_index = total_index + 1
		# 	number.append(is_number)
		

	

	return recognized_plates

def segment(plate_img):
	#binarize image. maybe we should look into other ways of doing this though..
	grayscale = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

	_, binary = adaptive_thresholding(grayscale, 13, 3)

	#crop out border
	binary = crop(binary)
	h,w = binary.shape
	binary = binary[2:h-2, 2:w-2]

	binary = fixBorder(binary)
	binary = binary.astype('uint8')

	#inverse
	binary = cv2.bitwise_not(binary)

	#apply closing
	square = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
	plus = np.array([[0,1,0],[1,1,1],[0,1,1]], np.uint8)
	hor = np.array([[1,1]], np.uint8)
	ver = np.array([[1],[1]], np.uint8)

	morphed = closing(binary, square)
	morphed = opening(morphed, hor)
	morphed = opening(morphed, ver)

	segmented_plates = []

	#edge detection

	edges = cv2.Canny(morphed, 50, 150)
	contours, hierarchy = cv2.findContours(edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

	valid_contours = []
	for contour in contours:
		duplicate = False
		x, y, w, h = cv2.boundingRect(contour)
		centroid = (x + w / 2, y - h / 2)
		for contour2 in valid_contours:
			x2, y2, w2, h2 = cv2.boundingRect(contour2)
			centroid2 = (x2 + w2 / 2, y2 - h2 / 2)
			dist = np.sqrt((centroid[0] - centroid2[0])**2 + (centroid[1] - centroid2[1])**2)
			h_ratio = min(h, h2) / max(h, h2)
			w_ratio = min(w, w2) / max(w, w2)
			if dist < 15 and h_ratio > 0.8 and w_ratio > 0.8:
				duplicate = True
				break 
		if not duplicate:
			valid_contours.append(contour)

	valid_contours.sort(key=lambda contour: cv2.boundingRect(contour)[0])

	#morphed = cv2.cvtColor(morphed, cv2.COLOR_GRAY2BGR)
	coords = []
	for contour in valid_contours:
		x, y, w, h = cv2.boundingRect(contour)
		aspect_ratio = w/h
		if 16/19 > aspect_ratio > 4/17 and h > len(morphed)/2:
			segment = morphed[y:y+h, x:x+w]
			white_pixels = np.sum(segment == 255) / 3
			white_ratio = white_pixels / (segment.size / 3)
			if white_ratio > 0.3:
				#cv2.rectangle(morphed, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Green rectangle with thickness 2	
				segmented_plates.append(segment)
				coords.append([x, x+w])


	while len(segmented_plates) > 6:
		heights = []
		for segment in segmented_plates:
			heights.append(segment.shape[0])
		median = np.median(heights)
		diff = [abs(height - median) for height in heights]
		index = np.argmax(diff)
		segmented_plates.pop(index)

	#find distances between letters
	distances = []
	for i in range(len(coords) - 1):
		distances.append(coords[i+1][0] - coords[i][1])

	if len(distances) > 0:
		index1 = np.argmax(distances) + 1
		distances[index1 - 1] = -1 * float('inf')
		index2 = np.argmax(distances) + 1
		dashes = (index1, index2)
	else:
		dashes = (10,10)
	
	if len(segmented_plates) < 6:
		segmented_plates = []

	for i in range(len(segmented_plates)):
		seg = closing(segmented_plates[i], square)
		segmented_plates[i] = seg

	return segmented_plates, morphed, dashes


def adaptive_thresholding(image, size, c):
	# Create empty lower/ background and upper/foreground matrices
	background = np.zeros(image.shape)
	foreground = np.zeros(image.shape)
	# Iterate over every pixxel in the image
	for x in range(len(image)):
		for y in range(len(image[x])):
			# TODO Compute the mean of the window (window of shape [2*size + 1, 2*size + 1])

			# i am a bit confused about size of window because above in the defined functions it says x + size upper bound (i assume exclusive)
			# like it is in python, but here it is asked for 2 * size + 1 which means it should be inclusive therefore i am adding + 1 in my code
			# also i am adding min and max to account for out of bounds and in that case i have smaller windows because i dont want to pad
			# since it would make the mean inaccurate

			mean = np.mean(image[max(0, x - size): min(image.shape[0], x + size + 1),
						   max(0, y - size): min(image.shape[1], y + size + 1)])

			# TODO Decide whether an image falls into the foreground or background
			if image[x, y] < mean - c:
				background[x, y] = 255
			else:
				foreground[x, y] = 255

	return background, foreground

def fixBorder(plate_img):
	h, w = plate_img.shape

	#check top corners
	# epsilon = int(w / 20)
	# i = 0
	# while i < h and (np.all(plate_img[i, 0:epsilon] == 255) or np.all(plate_img[i, w - epsilon:w] == 1)):
	# 	i += 1
	# 	plate_img = plate_img[i, :]
	# 	print('yes')
	top = np.sum(plate_img[0,:])
	epsilon = int (w / 2)
	i = 0
	max_i = int(h / 10)
	while top > epsilon and i < max_i:
		plate_img = plate_img[1:,:]
		i+= 1
		top = np.sum(plate_img[i,:])

	bottom = np.sum(plate_img[0:h, :])
	i = 0
	while bottom > epsilon and i < max_i:
		plate_img = plate_img[0:h-1, :]
		i += 1
		bottom = np.sum(plate_img[0:h-i, :])

	left = np.sum(plate_img[:, 0])
	epsilon = int(h / 2)
	i = 0
	max_i = int(w / 20)
	while left > epsilon and i < max_i:
		plate_img = plate_img[:, 1:]
		i += 1
		left = np.sum(plate_img[i, :])

	right = np.sum(plate_img[:, 0:w])
	i = 0
	while right > epsilon and i < max_i:
		plate_img = plate_img[:, 0:w - 1]
		i += 1
		right = np.sum(plate_img[:, 0:w - i])

	return plate_img


def closing(image, structure):
    image = cv2.dilate(image, structure)
    image = cv2.erode(image, structure)
    return image

def opening(image, structure):
    image = cv2.erode(image, structure)
    image = cv2.dilate(image, structure)
    return image

def crop(img):
	non_zero_pixels = cv2.findNonZero(img)

	x_min, y_min, w, h = cv2.boundingRect(non_zero_pixels)

	x_max = x_min + w
	y_max = y_min + h

	# Crop the plate
	cropped_plate = img[y_min:y_max, x_min:x_max]
	return cropped_plate

def resize(char):
	c_height, c_width = np.shape(char)

	number_1 = cv2.imread('dataset/SameSizeNumbers/1.bmp')
	number_1 = cv2.cvtColor(number_1, cv2.COLOR_BGR2GRAY)
	standard_height, standard_width = np.shape(number_1)

	#want to match height, then pad right side with 0s
	aspect_ratio = c_width / c_height
	new_width = int(standard_height * aspect_ratio)

	#resize
	resized_char = cv2.resize(char, (new_width, standard_height))

	#if smaller, pad
	if new_width < standard_width:
		padding_right = standard_width - new_width
		resized_char = cv2.copyMakeBorder(
			resized_char,
			top=0, bottom=0,  # No padding on top and bottom
			left=0, right=padding_right,  # Only pad on the right
			borderType=cv2.BORDER_CONSTANT,  # Constant padding
			value=[0, 0, 0]  # Padding color (black in this case)
		)
	#if larger, crop
	else:
		resized_char = resized_char[0:standard_height, 0:standard_width]

	return resized_char

def characterize(char):
    # Convert the input character to contours
    char_contours, _ = cv2.findContours(char, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not char_contours:
        return None, None, float('inf'), float('inf')  # Handle empty contours case

    # Assume the largest contour is the main shape
    char_contour = max(char_contours, key=cv2.contourArea)

    min_score_letter = float('inf')
    min_char_letter = None

    # Loop through reference letters and compare using matchShapes
    for file in os.listdir('dataset/SameSizeLetters'):
        reference = cv2.imread('dataset/SameSizeLetters/' + file, cv2.IMREAD_GRAYSCALE)

        # Extract contours from the reference
        ref_contours, _ = cv2.findContours(reference, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not ref_contours:
            continue

        # Assume the largest contour is the main shape
        ref_contour = max(ref_contours, key=cv2.contourArea)

        # Compare shapes using matchShapes
        difference_score = cv2.matchShapes(char_contour, ref_contour, cv2.CONTOURS_MATCH_I1, 0.0)

        if difference_score < min_score_letter:
            min_score_letter = difference_score
            min_char_letter = file.title()[0]

    min_score_number = float('inf')
    min_char_number = None

    # Loop through reference numbers and compare using matchShapes
    for file in os.listdir('dataset/SameSizeNumbers'):
        reference = cv2.imread('dataset/SameSizeNumbers/' + file, cv2.IMREAD_GRAYSCALE)

        # Extract contours from the reference
        ref_contours, _ = cv2.findContours(reference, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not ref_contours:
            continue

        # Assume the largest contour is the main shape
        ref_contour = max(ref_contours, key=cv2.contourArea)

        # Compare shapes using matchShapes
        difference_score = cv2.matchShapes(char_contour, ref_contour, cv2.CONTOURS_MATCH_I1, 0.0)

        if difference_score < min_score_number:
            min_score_number = difference_score
            min_char_number = file.title()[0]

    return min_char_letter, min_char_number, min_score_letter, min_score_number

# frame = cv2.imread('dataset/CharacterTestFrames/frame48.jpg')
# frames, morphed = segment(frame)

# cv2.imwrite('dataset/myFrameH.png', frames[0])
# cv2.imwrite('dataset/myFrame.png', morphed)

# #test frames[0]
# resized = resize(frames[0])
# cv2.imwrite('dataset/resized.png', resized)

# letter, number, letter_score, number_score = characterize(resized)

# print(letter, number, letter_score, number_score)

# images = []
# folder = sorted(os.listdir('dataset/CharacterTestFrames'), key=CaptureFrame_Process.numeric_sort)
# for file in folder:
# 	reference = cv2.imread('dataset/CharacterTestFrames/' + file)
# 	scale = 90 / reference.shape[0]
# 	reference = cv2.resize(reference, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

# 	images.append(reference)

# 	segments, reference, dashes = segment(reference)

# 	cv2.imwrite('dataset/WholeFrameLol/' + file, reference)

# 	i = 0
# 	for seg in segments:

# 		cv2.imwrite('dataset/Characters/' + file[0:11] + str(i) + '.png', seg)
# 		i+=1

# list = segment_and_recognize(images)
# for string in list:
# 	print(string)

# characters = []
# for file in os.listdir('dataset/Characters'):
# 	character = cv2.imread('dataset/Characters/' + file)
# 	character = cv2.cvtColor(character, cv2.COLOR_BGR2GRAY)
# 	resized_char = resize(character)

# 	characters.append([file, resized_char])

# 	cv2.imwrite('dataset/CharactersResized/' + file, resized_char)



def read_and_scale(test_files, path):
	images = []
	for file in test_files:
		frame_path = os.path.join(path, file)
		reference = cv2.imread(frame_path)
		scale = 90 / reference.shape[0]
		reference = cv2.resize(reference, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
		images.append(reference)
		segments, reference, dashes = segment(reference)
		i = 0
		for seg in segments:
			cv2.imwrite('dataset/Characters/' + file[0:11] + str(i) + '.png', seg)
			i+=1


	return images

def recognize(dir):
	test_files = sorted(os.listdir(dir), key=CaptureFrame_Process.numeric_sort)
	images = read_and_scale(test_files, dir)
	list = segment_and_recognize(images)
	file = 'dataset/recognized_plates.txt'
	with open(file, 'w') as f:
		for item in list:
			f.write(item + '\n')
