import cv2
import numpy as np
import json
import os
def find_junctions(mask):
    size = np.size(mask)
    skel = np.zeros(mask.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
    done = False
    while not done:
        eroded = cv2.erode(mask, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(mask, temp)
        skel = cv2.bitwise_or(skel, temp)
        mask = eroded.copy()
        done = (cv2.countNonZero(mask) == 0)
    y_idxs, x_idxs = np.where(skel == 255)
    coords = []
    for x, y in zip(x_idxs, y_idxs):
        nbhd = skel[max(y-1,0):y+2, max(x-1,0):x+2]
        count = np.count_nonzero(nbhd)
        if count > 3: 
            coords.append((int(x), int(y)))
    return coords
def calculate_connections(junctions, max_connections=3):
    connections_list = []
    num_junctions = len(junctions)
    for idx, (x, y) in enumerate(junctions):
        dists = []
        for jdx, (nx, ny) in enumerate(junctions):
            if idx != jdx:
                distance = np.sqrt((nx - x) ** 2 + (ny - y) ** 2)            
                width = 5  
                dists.append({'connection': jdx+1, 'distance': int(distance), 'width': width})
        dists.sort(key=lambda k: k['distance'])
        connections_list.append(dists[:max_connections])
    return connections_list
def process_masks(folder_path, json_file):
    for filename in os.listdir(folder_path):
        if filename.lower().endswith('.png'):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path, 0)
            _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
            junctions = find_junctions(binary)
            connections = calculate_connections(junctions)
            junction_objects = []
            for i, ((x, y), conn_nodes) in enumerate(zip(junctions, connections)):
                junction_objects.append({
                    "id": i + 1,
                    "cords": {"x": x, "y": y},
                    "connected_nodes": conn_nodes
                })
            output_json = {"junctions": junction_objects}          
            output_path = os.path.join(folder_path, filename.replace('.png', '_junctions.json'))
            with open(output_path, 'w') as f:
                json.dump(output_json, f, indent=4)
train_mask_dir = r"C:/Users/Admin/Documents/C-DAC Internship/Data/train/mask"
test_mask_dir = r"C:/Users/Admin/Documents/C-DAC Internship/Data/test/mask"
process_masks(train_mask_dir, "train_junctions.json")
process_masks(test_mask_dir, "test_junctions.json")
