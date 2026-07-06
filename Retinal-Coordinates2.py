import cv2
import numpy as np
import json
import os 
def find_junctions(mask):    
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
    
    return coords, skel

def calculate_connections(junctions, max_connections=3):
    
    connections_list = []
    
    for idx, (x, y) in enumerate(junctions):
        dists = []
        for jdx, (nx, ny) in enumerate(junctions):
            if idx != jdx:
                distance = np.sqrt((nx - x) ** 2 + (ny - y) ** 2)
                width = 5  
                dists.append({
                    'connection': jdx + 1,
                    'distance': int(distance),
                    'width': width
                })
        
        dists.sort(key=lambda k: k['distance'])
        connections_list.append(dists[:max_connections])
    
    return connections_list

def visualize_junctions(original_mask, junctions, output_path):   
    vis_img = cv2.cvtColor(original_mask, cv2.COLOR_GRAY2BGR)        
    for x, y in junctions:
        cv2.circle(vis_img, (x, y), 3, (0, 0, 255), -1)  # Red filled circle
    
    cv2.imwrite(output_path, vis_img)
    return vis_img

def process_masks(folder_path, output_folder):
    """Process all masks: find junctions, save JSON and visualization"""
    os.makedirs(output_folder, exist_ok=True)
    
    for filename in os.listdir(folder_path):
        if filename.lower().endswith('.png') or filename.lower().endswith('.jpg'):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path, 0)  # Grayscale
            _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)                       
            junctions, skeleton = find_junctions(binary.copy())
            connections = calculate_connections(junctions)                        
            junction_objects = []
            for i, ((x, y), conn_nodes) in enumerate(zip(junctions, connections)):
                junction_objects.append({
                    "id": i + 1,
                    "cords": {"x": x, "y": y},
                    "connected_nodes": conn_nodes
                })
            
            output_json = {"junctions": junction_objects}
            
            # Save JSON
            base_name = os.path.splitext(filename)[0]
            json_path = os.path.join(output_folder, f"{base_name}_junctions.json")
            with open(json_path, 'w') as f:
                json.dump(output_json, f, indent=4)
            
            # Save visualization image
            vis_path = os.path.join(output_folder, f"{base_name}_junctions.jpg")
            visualize_junctions(img, junctions, vis_path)
            
            print(f"Processed {filename}: Found {len(junctions)} junctions")

# Example usage
train_mask_dir = r"C:/Users/Admin/Documents/C-DAC Internship/Data/train/mask"
test_mask_dir = r"C:/Users/Admin/Documents/C-DAC Internship/Data/test/mask"

train_output_dir = r"C:/Users/Admin/Documents/C-DAC Internship/Retinal-Eye-Coordinates-Output"
test_output_dir = r"C:/Users/Admin/Documents/C-DAC Internship/Retinal-Eye-Coordinates-Output"

process_masks(train_mask_dir, train_output_dir)
process_masks(test_mask_dir, test_output_dir)

print("Processing complete!")
