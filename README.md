import cv2
import os
import sys
import random
import math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from ultralytics import YOLO
import datetime
import time
import rclpy  #type:ignore
from rclpy.node import Node #type:ignore
from sensor_msgs.msg import Image #type:ignore
from std_msgs.msg import String
import skimage.io
import torch
from torchvision import transforms
from PIL import Image as PILImage
import torch.nn.functional as F
import torch.nn as nn
from scipy.ndimage import median_filter , gaussian_filter

from my_package.parameter import Whether_Save_With_YOLO , Whether_Save_Binary_With_Mask ,Whether_Save_Prediction_Result,Focal_length  ,MODEL_LAYER_NUM ,channels_mask ,MODEL_PATH , Camera_Matrix , Distortion_Coefficients
from my_package.ImageProcessor import ImageProcessor_StageOne ,ImageProcessor_StageTwo , YOLO_Detect_Picture
from my_package.cvbridge import CvBridge
Target_Class_ID = 4


Baseline = 60  # mm
# Image resolution
image_width = 1280
image_height = 960


# ----------------------Calculte the depth with equation -----------------
def calculate_depth(disparity, focal_length_px, baseline_mm):
    # Depth (Z) = (focal length in pixels * baseline) / disparity
    disparity = np.abs(disparity)
    if disparity > 0:
        depth = (focal_length_px * baseline_mm) / disparity
        return depth
    else:
        return None

MODEL_LAYER_NUM = 1


def save_image_with_timestamp_check(image, path, timestamp, min_interval=0.1):
    if time.time() - timestamp < min_interval:  # 確保圖像至少間隔0.1秒
        print(f"Stale image for {path}, waiting for new image...")
        return False
    cv2.imwrite(path, image)
    print(f"Saved image to {path} at {timestamp}")
    return True

# ----------------------Convert Disparity to Point ---------------------

def cdtp(ui , center_coordinate,depth):
	return (ui-center_coordinate)*depth/Focal_length
	
	

def save_dataset(base_path, frame_input  , index=None ):
	i = 0 
	save_path_to = "/home/mic/sffbb/case/"
	if index : 
		output_path = f"{save_path_to}{index}_{base_path}.jpg"
		cv2.imwrite(output_path,frame_input) 
		return index	
	else :
		output_path = f"{save_path_to}{i}_{base_path}.jpg"
		while os.path.exists(output_path):
			i+=1
			output_path = f"{save_path_to}{i}_{base_path}.jpg"
		cv2.imwrite(output_path,frame_input) 
		return i
     
def save_dataset_base_line(base_path, frame_input  , index=None ):
	i = 0 
	save_path_to = "/home/mic/sffbb/diff_baseline/"
	if index : 
		output_path = f"{save_path_to}{index}_{base_path}.jpg"
		cv2.imwrite(output_path,frame_input) 
		return index	
	else :
		output_path = f"{save_path_to}{i}_{base_path}.jpg"
		while os.path.exists(output_path):
			i+=1
			output_path = f"{save_path_to}{i}_{base_path}.jpg"
		cv2.imwrite(output_path,frame_input) 
		return i

global time_to_shutdown
time_to_shutdown = False
can_detect = False
can_detect_right = False 
can_detect_left = False 
global frame_now


def call_back_la(msg):
    global time_to_shutdown
    # print("can detecet = === ",can_detect)
    print(msg.data)
    if (msg.data == "move_finish"):
        global can_detect
        can_detect = True
        print("can_detect", can_detect)
    if (msg.data == "U_la"):
        time_to_shutdown = True
        print("time_to_shutdown")


def get_new_image_callback(msg):
    global frame_now, frame_timestamp
    bridge = CvBridge()
    frame_now = bridge.imgmsg_to_cv2(msg)
    frame_timestamp = time.time()  # 記錄圖像接收時間
    print(f"in callback camera function at time {frame_timestamp}")

def pixel_to_camera_coords(point, depth_of_this_point) :
	u , v =point[0] ,point[1]
	pixel_vector = np.array([u, v, 1.0])
	K_inv = np.linalg.inv(Camera_Matrix)
	# 相機座標點 = Z * K^-1 * [u, v, 1]^T
	camera_coords = depth_of_this_point * K_inv.dot(pixel_vector)
	return camera_coords


def main():
    SOURCE_RIGHT_IMG = r"/home/mic/ros_tf/pic_right_image.jpg"
    SOURCE_LEFT_IMG = r"/home/mic/ros_tf/pic_left_image.jpg"
    SOURCE_MOVE_ONE_IMG = r'/home/mic/ros_tf/pic_move_one_image.jpg'
    yolo_model = YOLO(MODEL_PATH)
    rclpy.init()
    node = Node('yolo')
    pub = node.create_publisher(String, 'findPen', 10)
    sub = node.create_subscription(String, 'check_classif', call_back_la, 10)
    sub_img = node.create_subscription(Image, 'techman_image', get_new_image_callback, 1)
    pub_move_one = node.create_publisher(String , 'move_one',1)
    pub_img_pos = node.create_publisher(String, 'image_pos', 1)
    count_one = 0
    count_two = 0
    global can_detect
    image_paths = [SOURCE_LEFT_IMG, SOURCE_RIGHT_IMG]
    i=1
    while True:
        if count_one > 0 and count_two > 0:
            count_one = 0
            count_two = 0
        right = False
        left = False
        while True:
            print("???? model load finish next step ????")  # 備註如果達明手臂啟動位置太過接近會卡住
            while True:
                rclpy.spin_once(node)
                print("inwhile")
                if (can_detect == True):
                    print("can_detect in if ", can_detect)
                    can_detect = False
                    print("->->->-> move to right time  ", datetime.datetime.now())
                    break
            while True:
                rclpy.spin_once(node)
                break
            
            frame_input_one_move = frame_now
            if count_one == 0:
                count_one = 1
                cv2.imwrite(SOURCE_MOVE_ONE_IMG, frame_input_one_move)
                index_for_dataset = save_dataset("pic_image_this_mo" , frame_input_one_move )
                
                print("Save Move one Image  **** ")
                # YOLO predict right picture
                detect_move_one_picture = YOLO_Detect_Picture(SOURCE_MOVE_ONE_IMG,  # 要偵測的圖片路徑
                                                           yolo_model,  # 模型
                                                           'detect_output_move_one.jpg',# 如果要轉二值圖的路徑 (whether_save_combine) 要改為True 往下數第三行
                                                           'pic_move_one_yolo_predict.jpg',# 儲存預測後的結果圖 result at path /home/mic/ros_tf
                                                           whether_save=Whether_Save_With_YOLO,# 如果要store預測後的結果 results at path /home/mic/ros_tf/runs/segment/predict
                                                           whether_save_combine=Whether_Save_Binary_With_Mask  # 如果要轉二值圖
                                                           )
                l_center_point_mo, l_angle_mo, l_bbox_mo, result_mo = detect_move_one_picture.object_main()  # 回傳中心點 , 筆的角度 ，bounding box的座標加中心點(result 圖片有) , _  ; data_type : list
                image_x_mo, image_y_mo = l_center_point_mo[0][0], l_center_point_mo[0][1]  # image_x corrdinate of right image
                print(" Pixel Center : ", image_x_mo, image_y_mo)
                checkla = 0
                if (image_x_mo != 0.0) and (image_y_mo != 0.0):
                    clipp_ = l_angle_mo[0]
                    if not right and not left:
                        robot_x, robot_y = 805.0, 287.5
                    elif right and not left:
                        robot_x, robot_y = 805.0, 287.5 - 132.74
                    elif not right and left:
                        robot_x, robot_y = 805.0, 287.5 + 102.47
                    # print("right and left situation : ", right, left)
                    robot_target_x = robot_x - (image_y_mo / 25) * 10
                    right_to_center = 640-image_x_mo
                    y_com = right_to_center/10 if right_to_center>=0 else right_to_center/10.1
                    robot_target_y = (robot_y - (image_x_mo / 25) * 10) / 1.3 
                    if clipp_[0]:
                        clipp = - clipp_[1]
                    else:
                        clipp = clipp_[1]
                    msg = String()
                    msg.data = "stop"
                    pub.publish(msg)
                   
                    can_detect = False
                    break
                elif ((can_detect == True) & (left == True) & checkla == 0):
                    print("here3")
                    msg = String()
                    msg.data = "nothing"
                    pub.publish(msg)
                    # left = False
                    can_detect = False
                    # checkla = 0
                    break;
                else:
                    print("Position Didn't Get The Pen ")
                    
                    
        msg_move = String()
        msg_move.data = str(robot_target_x+10) + "," + str(robot_target_y-15)
        pub_move_one.publish(msg_move)  #移動到目標點上方
     
	
        # 拍右圖
        can_detect = False
        last_timestamp = frame_timestamp  # 記錄當前時間
        while True:
            rclpy.spin_once(node)
            if can_detect and frame_timestamp > last_timestamp:  # 確保新圖像已接收
                can_detect = False
                msg = String()
                msg.data = "stop"
                pub.publish(msg)
                break
        while True:
            rclpy.spin_once(node)
            break
        frame_input_right = frame_now
        cv2.imwrite(SOURCE_RIGHT_IMG , frame_input_right)
        print("Save Right Image !!!!")
        
        #Just for rightside testing (top)
        detect_right_picture = YOLO_Detect_Picture(SOURCE_RIGHT_IMG,      # 要偵測的圖片路徑
                                                      yolo_model,           # 權重路徑
                                                      'detect_output_right.jpg', # 如果要轉二值圖的路徑 (whether_save_combine) 要改為True
                                                     'pic_right_yolo_predict.jpg',# 儲存預測後的結果圖 result at path /home/mic/ros_tf
                                                     whether_save=Whether_Save_With_YOLO,# 如果要store預測後的結果 results at path /home/mic/ros_tf/runs/segment/predict
                                                     whether_save_combine=Whether_Save_Binary_With_Mask  # 如果要轉二值圖
                                                    )
        l_center_point_r, l_angle_r, l_bbox_r, result_r = detect_right_picture.object_main()
        image_x_right = l_center_point_r[0][0]
        image_y_right = l_center_point_r[0][1]
        print("Right Pixel Center : ", image_x_right, image_y_right)     
        #Just for rightside testing (bottom)
        
        #存測試資料集(top)
        save_dataset("pic_image_right", frame_input_right , index_for_dataset)
       	#存測試資料集 (bottom)
        
        
        count = 0
        
        can_detect = False
        print("*************************************************************************", can_detect)
        # 拍左圖 40
        
        while True:
            rclpy.spin_once(node)
            if can_detect :
                can_detect = False
                break
        while True:
            rclpy.spin_once(node)
            break

        frame_input_left = frame_now
        if count_two == 0:
            count_two = 1
            cv2.imwrite("/home/mic/sffbb/diff_baseline/40mm.jpg",frame_input_left)
            baseline_i = save_dataset_base_line("40mm",frame_input_left)
            save_dataset_base_line("right",frame_input_right,baseline_i)
            cv2.imwrite(SOURCE_LEFT_IMG, frame_input_left)
            
            #儲存資料集
            save_dataset("pic_image_left", frame_input_left , index_for_dataset)
            #儲存資料集
            
            print("Save Left Image  !!!!")
            while True:
                rclpy.spin_once(node)
                if can_detect :
                    can_detect = False
                    break
            while True:
                rclpy.spin_once(node)
                break
            frame_input_left = frame_now
            cv2.imwrite("/home/mic/sffbb/diff_baseline/40mm.jpg",frame_input_left)
            
            while True:
                rclpy.spin_once(node)
                if can_detect :
                    can_detect = False
                    break
            while True:
                rclpy.spin_once(node)
                break
            frame_input_left = frame_now
            cv2.imwrite("/home/mic/sffbb/diff_baseline/50mm.jpg",frame_input_left)
            save_dataset_base_line("50mm",frame_input_left,baseline_i)
            while True:
                rclpy.spin_once(node)
                if can_detect :
                    can_detect = False
                    break
            while True:
                rclpy.spin_once(node)
                break
            frame_input_left = frame_now
            cv2.imwrite("/home/mic/sffbb/diff_baseline/60mm.jpg",frame_input_left)
            save_dataset_base_line("60mm",frame_input_left,baseline_i)
            while True:
                rclpy.spin_once(node)
                if can_detect :
                    can_detect = False
                    break
            while True:
                rclpy.spin_once(node)
                break
            frame_input_left = frame_now
            cv2.imwrite("/home/mic/sffbb/diff_baseline/70mm.jpg",frame_input_left)
            while True:
                rclpy.spin_once(node)
                if can_detect :
                    can_detect = False
                    break
            while True:
                rclpy.spin_once(node)
                break
            frame_input_left = frame_now
            cv2.imwrite("/home/mic/sffbb/diff_baseline/70mm.jpg",frame_input_left)
            save_dataset_base_line("70mm",frame_input_left,baseline_i)
            # YOLO predict left picture
            #Just for testing left side (top)
            detect_left_picture = YOLO_Detect_Picture(SOURCE_LEFT_IMG,      # 要偵測的圖片路徑
                                                      yolo_model,           # 權重路徑
                                                      'detect_output_left.jpg', # 如果要轉二值圖的路徑 (whether_save_combine) 要改為True
                                                     'pic_left_yolo_predict.jpg',# 儲存預測後的結果圖 result at path /home/mic/ros_tf
                                                     whether_save=Whether_Save_With_YOLO,# 如果要store預測後的結果 results at path /home/mic/ros_tf/runs/segment/predict
                                                     whether_save_combine=Whether_Save_Binary_With_Mask  # 如果要轉二值圖
                                                    )
            l_center_point_l, l_angle_l, l_bbox_l, result_l = detect_left_picture.object_main()  # list () left
            image_x_left = l_center_point_l[0][0]
            image_y_left = l_center_point_l[0][1]
            print("Left Pixel Center : ", image_x_left, image_y_left)
            #Just for testing left side (bottom)
		
            # Caculate disparity ----------(top)
            image_paths = [SOURCE_LEFT_IMG,SOURCE_RIGHT_IMG]
            processor = ImageProcessor_StageOne(yolo_model, image_paths)
            #results_predict = yolo_model.predict(image_paths)
            # 假設目標類別為4
            target_class_id = Target_Class_ID
            input_images = processor.preprocess_images(image_paths)
            feature_maps = processor.get_feature_maps(input_images)
            fmap1, fmap2 = processor.visualize_combined_feature_maps(feature_maps)
            detections = processor.detect_objects(input_images)
            disparity_bbox, centers, bounding_box_coordinates, y_disparity_of_bbox = processor.calculate_disparity(detections,Target_Class_ID)
            # print(f"Disparity Bounding Box : {disparity_bbox}")
            scales = 1280 // fmap1.shape[1]
            if disparity_bbox is not None:
                if len(centers) >= 2:
                    # 選擇左影像的物體中心點，縮小下採樣的倍率以適應特徵圖座標
                    x_center = int(centers[0][0] / scales)
                    y_center = int(centers[0][1] / scales)
                    window_width = (bounding_box_coordinates[0][2] - bounding_box_coordinates[0][0]) / scales
                    if fmap1 is not None and fmap2 is not None:
                        calculated_disparity = processor.calculate_disparity_from_fmaps_SAD(
                            fmap1, fmap2, bounding_box_coordinates[0], x_center, y_center, y_disparity_of_bbox,
                            window_width=int(window_width)
                        )
                        calculated_disparity = disparity_bbox if calculated_disparity == None else calculated_disparity
                        error_of_disparity = abs(calculated_disparity - disparity_bbox)
                        if calculated_disparity is not None and (error_of_disparity < 9 or abs(y_disparity_of_bbox)>15):
                            print(f"Disparity (from stage one feature map matching): {calculated_disparity}")
                            stage_two = ImageProcessor_StageTwo(yolo_model, abs(calculated_disparity),
                                                                bounding_box_coordinates[0],
                                                                x_center,
                                                                y_center, result_l ,channels_mask)
                            # stage_two.visualize_feature_maps(source_left, source_right)
                            final_disparity, final_disparity_top, final_disparity_bottom = stage_two.process_images(
                                SOURCE_LEFT_IMG, SOURCE_RIGHT_IMG,
                                y_disparity_of_bbox)
                            print(f"Disparity (from stage two feature map matching): {final_disparity} ")
                        else:
                            stage_two = ImageProcessor_StageTwo(yolo_model, disparity_bbox, bounding_box_coordinates[0],
                                                                x_center,
                                                                y_center, result_l , channels_mask)
                            # stage_two.visualize_feature_maps(source_left, source_right)
                            final_disparity, final_disparity_top, final_disparity_bottom = stage_two.process_images(
                                SOURCE_LEFT_IMG, SOURCE_RIGHT_IMG,
                                y_disparity_of_bbox)
                            print(
                                f"Disparity (from stage two feature map matching): {final_disparity} , top : {final_disparity_top},bottom : {final_disparity_bottom}")
                    else:
                        print(
                            f"No target class (ID {target_class_id}) detected in both images using model(img_tensor).")


            print("Disparity of Center Part : ", final_disparity)
           
            disparity = final_disparity

            # Caculate disparity ----------(bottom)

            # ------- Caculate the Depth Angle of Target (top)--------------#
            disparity = disparity if np.abs(disparity) > 147 else 147.5  # 這個設置是怕到撞桌子(太硬了)

            upper_side_disparity = final_disparity_top
            lower_side_disparity = final_disparity_bottom
            # disparity = image_x_right - image_x_left #+ disparity_y # 這個表現還行
            depth = calculate_depth(disparity, Focal_length, Baseline)
            if depth:
                depth1 = calculate_depth(upper_side_disparity, Focal_length, Baseline)
                depth2 = calculate_depth(lower_side_disparity, Focal_length, Baseline)
                print("Depth 1 and 2 ", depth1, depth2)
                #if (depth > depth1 and depth > depth2) or (depth < depth1 and depth < depth2): depth = min(depth1, depth2)  # 例外case處理
                print("Ceneter Depth:", depth)
                robot_z = (627.39 - 122.) - (depth - 70.) - 13.5
                
                try_point = pixel_to_camera_coords((image_x_right,image_y_right) , depth)
                print(f"Using Camera Matrix find X,Y : {try_point} , Original : {robot_target_x} , {robot_target_y}")

                #point_top = (cdtp(l_bbox_r[0][0], 640 , depth1), cdtp(l_bbox_r[0][1], 480,depth1) )
                #point_bottom = (cdtp(l_bbox_r[1][0], 640 , depth2), cdtp(l_bbox_r[1][1], 480,depth2) )
                #point_top = (cdtp(l_bbox_r[0][0], 0,depth1), cdtp(l_bbox_r[0][1], 0,depth1) )
                #point_bottom = (cdtp(l_bbox_r[1][0], 0,depth1), cdtp(l_bbox_r[1][1], 0,depth1))
                #point_top = (cdtp(l_bbox_r[0][0], l_bbox_r[2][0] , depth1), cdtp(l_bbox_r[0][1], l_bbox_r[2][1],depth1) )
                #point_bottom = (cdtp(l_bbox_r[1][0], l_bbox_r[2][0],depth1), cdtp(l_bbox_r[1][1], l_bbox_r[2][1],depth1))
                point_top = (cdtp((l_bbox_r[0][0]+l_bbox_r[2][0])/2, 640 , depth1), cdtp((l_bbox_r[0][1]+l_bbox_r[2][1])/2, 480,depth1) )
                point_bottom = (cdtp((l_bbox_r[1][0]+l_bbox_r[2][0])/2, 640 , depth2), cdtp((l_bbox_r[1][1]+l_bbox_r[2][1])/2, 480,depth2) )
                
                delta_z = depth1 - depth2
                
                delta_x = point_top[0]-point_bottom[0] 
                delta_y = point_top[1]-point_bottom[1]

                pixel_length = math.sqrt(delta_x ** 2 + delta_y ** 2)
                # bbox_pixel_length = np.linalg.norm(np.array(l_bbox_r[0])-np.array(l_bbox_r[1]))
                # b = bbox_pixel_length/Focal_length*depth
                print("DDDD : ", delta_z, pixel_length)

                ang = np.arctan2(delta_z, pixel_length)
                print("depth angle tan : ", ang)

                #depth_angle_value_ = (np.pi / 2 - ang) #目標物的斜率
                depth_angle_value_ = ang if (abs(upper_side_disparity-disparity)>1.5 or abs(lower_side_disparity-disparity)>1.5 ) else 0 #目標物的斜率 


            else:
                print("Invalid disparity ; cannot calculate depth.")
            # -------Caculate the Depth Angle of Target (bottom)--------------#


            robot_target_z = robot_z
            
            #robot_target_z += 20 #只要拍資料集的話

            # if 200>right_to_center > 10 :
            #     robot_target_y = robot_target_y #+(depth-518.9)/5
            # elif 200<right_to_center:
            #     robot_target_y = robot_target_y + (depth-518.9)/4 
            # elif -200<right_to_center<-10:
            #     robot_target_y = robot_target_y - (depth-518.9)/6 
            # elif right_to_center<=-200:
            #      robot_target_y = robot_target_y - (depth-518.9)/4 
            robot_target_y += y_com*depth/518.9
            print(" Robot Target X : ", robot_target_x)
            print(" Robot Target Y : ", robot_target_y)
            print(" Robot Target Z : ", robot_target_z)
            print(" Clip : ", clipp) #degree
            print(" Depth Angle : ", depth_angle_value_) #radians
            msg = String()
            msg.data = str(robot_target_x) + "," + str(robot_target_y) + "," + str(300) + "," + str(clipp) + "," + str(depth_angle_value_) + ","
            pub_img_pos.publish(msg)
            print("Finish hhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh ")
            print("Resart May ///")
    node.destroy_node()
    rclpy.shutdown()
    print("The Node Shutdown")


if __name__ == "__main__":
    main()	# -code-2
