import cv2
import numpy as np
import json
from skimage.morphology import skeletonize, remove_small_objects
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import os
def read_and_binarize(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    _, bw = cv2.threshold(img, 127, 1, cv2.THRESH_BINARY)  
    return bw.astype(bool)
def clean_mask(bw_bool, min_size=64):    
    cleaned = remove_small_objects(bw_bool, min_size=min_size)
    return cleaned
def compute_skeleton(bw_bool):
    ske = skeletonize(bw_bool)
    ske = ske.astype(np.uint8)  
    return ske
def prune_skeleton(skel, iterations=10):
  
    sk = skel.copy().astype(np.uint8)
    kernel = np.ones((3,3), dtype=np.uint8)
    for _ in range(iterations):        
        neigh = ndi.convolve(sk, kernel, mode='constant', cval=0)       
        endpoints = (sk == 1) & (neigh == 2)
        if not endpoints.any():
            break
        sk[endpoints] = 0
    return sk

def detect_junction_mask(skel):    
    kernel = np.ones((3,3), dtype=np.uint8)
    neigh_all = ndi.convolve(skel.astype(np.uint8), kernel, mode='constant', cval=0)
    neigh_excluding_center = neigh_all - skel      
    junction_mask = (skel == 1) & (neigh_excluding_center >= 3)
    return junction_mask.astype(np.uint8)
def centroids_from_junction_mask(junction_mask, min_component_size=1):
    labels, n = ndi.label(junction_mask)
    centroids = []
    for lab in range(1, n+1):
        coords = np.column_stack(np.where(labels == lab))  
        if coords.shape[0] < min_component_size:
            continue        
        r_mean = float(coords[:,0].mean())
        c_mean = float(coords[:,1].mean())
        centroids.append((int(round(c_mean)), int(round(r_mean))))  
    return centroids
def compute_connections(centroids, k=3):
    if len(centroids) == 0:
        return []
    pts = np.array(centroids)
    tree = cKDTree(pts)
    dists, idxs = tree.query(pts, k=min(k+1, len(pts)))
    connections_list = []
    for i in range(len(pts)):       
        neighbors = []
        for dist, jidx in zip(dists[i][1:], idxs[i][1:]):
            neighbors.append({
                "connection": int(jidx) + 1,            
                "distance": int(round(float(dist))),
                "width": int(np.random.randint(3, 7))  
            })
        connections_list.append(neighbors)
    return connections_list

def draw_visual(skel, centroids, out_path, radius=3):
    h, w = skel.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)  
    out[skel==1] = (255,255,255)   
    for (x,y) in centroids:
        cv2.circle(out, (int(x), int(y)), radius, (0,0,255), thickness=-1, lineType=cv2.LINE_AA)
    cv2.imwrite(out_path, out)
    return out_path

def process_image(input_path, output_img_path, output_json_path,
                  clean_min_size=64, prune_iters=12, junction_min_comp=1, dot_radius=3):
    bw = read_and_binarize(input_path)
    bw = clean_mask(bw, min_size=clean_min_size)
    ske = compute_skeleton(bw)
    ske = prune_skeleton(ske, iterations=prune_iters)
    junction_mask = detect_junction_mask(ske)
    centroids = centroids_from_junction_mask(junction_mask, min_component_size=junction_min_comp)
    connections = compute_connections(centroids, k=3)   
    out_json = {"junctions": []}
    for i, (x,y) in enumerate(centroids):
        out_json["junctions"].append({
            "id": i+1,
            "cords": {"x": int(x), "y": int(y)},
            "connected_nodes": connections[i]
        })
    with open(output_json_path, "w") as f:
        json.dump(out_json, f, indent=2)
    draw_visual(ske, centroids, output_img_path, radius=dot_radius)
    return centroids, output_img_path, output_json_path

if __name__ == "__main__":
    input_path = r"C:/Users/Admin/Documents/C-DAC Internship/13.png"
    out_img = r"C:/Users/Admin/Documents/C-DAC Internship/Retinal-Eye-Coordinates-Output/13_junctions_vis.png"
    out_json = r"C:/Users/Admin/Documents/C-DAC Internship/Retinal-Eye-Coordinates-Output/13_junctions.json"

    cents, img_path, json_path = process_image(input_path, out_img, out_json,
                                               clean_min_size=64, prune_iters=12,
                                               junction_min_comp=1, dot_radius=4)
    print("Saved:", img_path, json_path)
    print("Detected junctions:", len(cents))
