import json
import os

import numpy as np
from PIL import Image
from tqdm import tqdm
import copy
import torch
import json
import os
import math

import cv2
import parmap

BOX_KEYS= ['answer_bbox', 'evidence_bbox', 'encompass_bbox']

mpdoc_train_ann = 'PinPoint-Dataset/MPDocVQA/pinpoint_mpdoc_train_format.json' # Train file directory
mpdoc_val_ann = 'PinPoint-Dataset/MPDocVQA/pinpoint_mpdoc_val.json' # Valdiation file direcotry

image_root = 'PinPoint-Dataset/MPDocVQA/images' # Image file directory
save_dir = 'PinPoint-Dataset/MPDocVQA' # Save direcotry

os.makedirs(save_dir, exist_ok=True)
os.makedirs(os.path.join(save_dir, 'images'), exist_ok=True)

def concat_images_square_grid_cv2(image_paths, bg_color=(255, 255, 255)):
    images = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in image_paths]
    image_sizes = [(img.shape[1], img.shape[0]) for img in images]  # (width, height)
    widths, heights = zip(*image_sizes)
    max_w, max_h = max(widths), max(heights)
    NUM = len(images)

    best_cols = 1
    min_diff = float('inf')
    for cols in range(1, NUM + 1):
        rows = math.ceil(NUM / cols)
        diff = abs(cols * max_w - rows * max_h)
        if diff < min_diff:
            best_cols = cols
            min_diff = diff

    cols = best_cols
    rows = math.ceil(NUM / cols)

    canvas = np.full((rows * max_h, cols * max_w, 3), bg_color, dtype=np.uint8)

    for idx, img in enumerate(images):
        h, w = img.shape[:2]
        row = idx // cols
        col = idx % cols
        y1 = row * max_h
        x1 = col * max_w
        canvas[y1:y1 + h, x1:x1 + w] = img

    return Image.fromarray(canvas), image_sizes, rows, cols

def split_list(lst, n):
    k, m = divmod(len(lst), n)
    return [lst[i*k + min(i, m):(i+1)*k + min(i+1, m)] for i in range(n)]

def process_mp(data_list, type, page_limit=[0, 99999]):

    new_data_list = []
    for d in tqdm(data_list, desc=type):
        
        new_data = {}
        new_data['questionId'] = d['questionId']
        if 'question' in d:
            new_data['question'] = d['question']
        if 'answers' in d:
            new_data['answers'] = d['answers']

        if 'answer_bbox' in d:
            new_data['answer_bbox'] = d['answer_bbox']
        
        if 'evidence_bbox' in d:
            new_data['evidence_bbox'] = d['evidence_bbox']
        
        if 'encompass_bbox' in d:
            new_data['encompass_bbox'] = d['encompass_bbox']

        if 'page_ids' in d:
            page_ids = d['page_ids']

        if not (page_limit[0] <= len(page_ids) <= page_limit[1]):
            continue

        image_paths = []
        for i in page_ids:
            image_paths.append(f"{image_root}/{i}.jpg")
        concated_img, before_concat_sizes, rows, cols = concat_images_square_grid_cv2(image_paths)
        
        page_idx = d['answer_page_idx']
        row_idx = int(page_idx/cols)
        col_idx = int(page_idx%cols)

        image_width, image_height = concated_img.size
        image_width = image_width / cols
        image_height = image_height / rows
        append_width = image_width*col_idx
        append_height = image_height*row_idx

        for key in BOX_KEYS:
            if key in new_data:
                new_box = []
                for box in new_data[key]:
                    box[0] += append_width
                    box[0] = box[0]//2
                    box[2] += append_width
                    box[2] = box[2]//2
                    box[1] += append_height
                    box[1] = box[1]//2
                    box[3] += append_height
                    box[3] = box[3]//2
                    new_box.append(box)
                new_data[key] = new_box

        new_data['page_len'] = len(page_ids)
        new_data['image'] = str(d['questionId']) + '.jpg'

        w_c, h_c = concated_img.size              # (width, height)
        concated_img = concated_img.resize(
            (w_c // 2, h_c // 2)
        )

        image_name = str(d['questionId']) + '.jpg'
        concated_img.save(os.path.join(save_dir, 'images', image_name),"JPEG")
        new_data_list.append(new_data)
    return new_data_list

def process(ann_path, type, page_limit=[0, 99999]):
    data_list = []
    with open(ann_path, "r") as f:
        data = json.load(f)
        num_cores = 32
        data_split = split_list(data, num_cores)
        results = parmap.map(process_mp, data_split, type, page_limit, pm_pbar=True, pm_processes=num_cores)
        for res in results:
            data_list.extend(res)

    with open(os.path.join(save_dir, f'{type}.json'), 'w') as outfile:
        json.dump(data_list, outfile, indent=4)

    print(type, len(data_list))


process(mpdoc_train_ann, 'train', [0, 8])
process(mpdoc_val_ann, 'val')