import cv2
import numpy as np


def plate_detection(image):
    image = cv2.blur(image, (3,3))
    hsv_img = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colorMin = np.array([9,100,100])
    colorMax = np.array([48,255,200])
    mask_hsv = cv2.inRange(hsv_img, colorMin, colorMax)
    
    square = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    mask_hsv = cv2.dilate(mask_hsv, square)
    mask_hsv = cv2.dilate(mask_hsv, square)
    mask_hsv = closing(mask_hsv, square)
    mask_hsv = cv2.erode(mask_hsv, square)
    mask_hsv = cv2.erode(mask_hsv, square)

    mask_hsv = cv2.erode(mask_hsv, square)
    mask_hsv = opening(mask_hsv, square)
    mask_hsv = cv2.dilate(mask_hsv, square)
    mask_hsv = cv2.dilate(mask_hsv, square)

    filtered_image = cv2.bitwise_and(image, image, mask=mask_hsv)
    return filtered_image

    grayscale = cv2.cvtColor(filtered_image, cv2.COLOR_BGR2GRAY)
    _, grayscale = cv2.threshold(grayscale, 1, 255, cv2.THRESH_BINARY)

    gradientx = cv2.Scharr(grayscale, cv2.CV_64F, 1, 0)
    gradienty = cv2.Scharr(grayscale, cv2.CV_64F, 0, 1)

    magnitude = cv2.magnitude(gradientx, gradienty)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    edges = magnitude.astype(np.uint8)

    contours, heirarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    rectangles = []
    for contour in contours:
        # approximate contour to a polygon
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # check if rectangle + correect aspect ratio
        if len(approx) == 4:
            (x, y), (w, h), angle  = cv2.minAreaRect(approx)
            aspect_ratio = max(w, float(h)) / min(w, float(h))
            ideal_ratio = float(52) / float(11)
            epsilon = 1.8
            if np.abs(aspect_ratio - ideal_ratio) < epsilon:
                rectangles.append(approx)

    valid_rectangles = []
    polygon_count = 0
    if (len(rectangles) > 1):
        for rect in rectangles:
            x, y, w, h = cv2.boundingRect(rect)
            cropped = filtered_image[y:(y+h), x:(x+w)]
            cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            _, cropped = cv2.threshold(cropped, 100, 255, cv2.THRESH_BINARY)
            gradientx = cv2.Scharr(cropped, cv2.CV_64F, 1, 0)
            gradienty = cv2.Scharr(cropped, cv2.CV_64F, 0, 1)
            magnitude = cv2.magnitude(gradientx, gradienty)
            magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
            edges = magnitude.astype(np.uint8)
            cropped_countours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            for contour in cropped_countours:
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                if len(approx) >= 3:
                    polygon_count += 1
            if polygon_count >= 5:
                valid_rectangles.append(rect)
    else:
        if (len(rectangles) == 1):
            valid_rectangles.append(rectangles[0])
    for rect in valid_rectangles:
         if len(rect) > 3:
            cv2.drawContours(image, [rect], -1, (0, 255, 0), 2)
    return image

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