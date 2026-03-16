from datetime import datetime
import cv2

def save_img_with_ts(content, prefix):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f'./img_test/{prefix}_{timestamp}.jpg'
    with open(filename, "wb") as img_file:
        img_file.write(content)

def save_img_with_ts_2(img_array, prefix):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f'./img_test_ISO/{prefix}_{timestamp}.jpg'
    cv2.imwrite(filename, img_array)