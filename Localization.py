import cv2
import numpy as np


def plate_detection(image):
    """
    In this file, you need to define plate_detection function.
    To do:
        1. Localize the plates and crop the plates
        2. Adjust the cropped plate images
    Inputs:(One)
        1. image: captured frame in CaptureFrame_Process.CaptureFrame_Process function
        type: Numpy array (imread by OpenCV package)
    Outputs:(One)
        1. plate_imgs: cropped and adjusted plate images
        type: list, each element in 'plate_imgs' is the cropped image(Numpy array)
    Hints:
        1. You may need to define other functions, such as crop and adjust function
        2. You may need to define two ways for localizing plates(yellow or other colors)
    """
    # Journes work:
    # hsv_img = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # colorMin = np.array([0,130,100])
    # colorMax = np.array([50,255,190])
    # mask_hsv = cv2.inRange(hsv_img, colorMin, colorMax)
    # filtered_image = cv2.bitwise_and(image, image, mask=mask_hsv)
    #
    # plate_images = crop(image, filtered_image)

    # TODO: Replace the below lines with your code.
    # plate_images = [image, image, image]

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gradientx = cv2.Scharr(grayscale, cv2.CV_64F, 1, 0)
    gradienty = cv2.Scharr(grayscale, cv2.CV_64F, 0, 1)

    magnitude = cv2.magnitude(gradientx, gradienty)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    edges = magnitude.astype(np.uint8)
    _, binary = cv2.threshold(edges, 45, 255, cv2.THRESH_BINARY)
    #TODO: apply morphology to clean up noise and connect disconnected lines.
    small_square = np.array([[1,1],[1,1]], np.uint8)
    plus = np.array([[0,1,0],[1,1,1],[0,1,0]], np.uint8)
    square = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], np.uint8)

    binary = opening(binary, plus)

    # binary = cv2.erode(binary, small_square)
    # binary = opening(binary, small_square)

    binary = closing(binary, small_square)
    contours, heirarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    canvas = np.zeros_like(binary)
    cv2.drawContours(canvas, contours, -1, (255, 255, 255), thickness=1)

    return canvas

def crop(image, filtered_image):
    # Case for 1 license plate per filtered image
    boolean_img = np.all(filtered_image != [0, 0, 0], axis=-1)
    indices = np.where(boolean_img == True)
    min_x = indices[0].min()
    max_x = indices[0].max()
    min_y = indices[1].min()
    max_y = indices[1].max()
    cropped_img = image[min_x:max_x, min_y:max_y]
    return cropped_img

def localization_evaluation(frames):
    return 0

def opening(image, structure):
    image = cv2.erode(image, structure)
    image = cv2.dilate(image, structure)
    return image

def closing(image, structure):
    image = cv2.dilate(image, structure)
    image = cv2.erode(image, structure)
    return image

image = cv2.imread('dataset/TestFrames/frame48.jpg')
#image = cv2.imread('dataset/TestFrames/frame336.jpg')
result = plate_detection(image)
cv2.imwrite('dataset/MyTestFolder/result.jpg', result)
print("Hello Test")
