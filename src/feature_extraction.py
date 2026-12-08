#!/usr/bin/env python3

#==============================================================================#
#                                  DEPENDENCIES                                #
#==============================================================================#

import os
import cv2
import time
from pathlib import Path
from PIL import Image

import numpy as np
import pandas as pd

import torch
from transformers import AutoImageProcessor, AutoModel

#==============================================================================#
#                                HELPER FUNCTIONS                              #
#==============================================================================#

def create_fruit_mask(image):

    h, w = image.shape[:2]

    # Smooth image
    smooth = cv2.GaussianBlur(image, (5, 5), 0)

    # Convert to LAB
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Estimate background from image borders
    border = np.concatenate([
        lab[0, :, :],
        lab[-1, :, :],
        lab[:, 0, :],
        lab[:, -1, :]
    ])

    bg = np.median(border, axis=0)

    # Calculate color distance from background
    chroma = np.linalg.norm(lab[:, :, 1:] - bg[1:], axis=2)
    light = np.abs(lab[:, :, 0] - bg[0])

    dist = chroma + 0.25 * light

    # Normalize distance
    dist = cv2.normalize(
        dist, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Otsu thresholding
    _, mask = cv2.threshold(
        dist, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Morphological operations
    kernel = np.ones((10, 10), np.uint8)

    # Remove small noise
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    # Close gaps between fruit regions
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    # Find external contours
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:

        # Select largest contour
        largest = max(contours, key=cv2.contourArea)

        # Fill the entire fruit region
        fruit_mask = np.zeros((h, w), dtype=np.uint8)

        cv2.drawContours(
            fruit_mask, [largest], -1, 255, cv2.FILLED
        )

        # Expand the mask slightly to capture mold
        expand_kernel = np.ones((9, 9), np.uint8)

        fruit_mask = cv2.dilate(
            fruit_mask, expand_kernel, iterations=1
        )

        return fruit_mask

    return mask


# Get masked image
def mask_image(path):
    image = cv2.imread(path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Generate mask
    mask = create_fruit_mask(image)

    # Apply mask
    masked_image = cv2.bitwise_and(image_rgb, image_rgb, mask=mask)

    return masked_image

# Get HSV Features
# HSV Color Histogram with Fruit Mask
def extract_hsv_histogram(image_path):

    # Load image
    image = cv2.imread(image_path)

    # Generate intelligent fruit mask
    mask = create_fruit_mask(image)

    # Convert BGR to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Calculate masked histogram for each channel
    h_hist = cv2.calcHist([hsv], [0], mask, [32], [0, 180])
    s_hist = cv2.calcHist([hsv], [1], mask, [32], [0, 256])
    v_hist = cv2.calcHist([hsv], [2], mask, [32], [0, 256])

    # Normalize histograms
    h_hist = cv2.normalize(h_hist, h_hist, norm_type=cv2.NORM_L1).flatten()
    s_hist = cv2.normalize(s_hist, s_hist, norm_type=cv2.NORM_L1).flatten()
    v_hist = cv2.normalize(v_hist, v_hist, norm_type=cv2.NORM_L1).flatten()

    # Combine into one feature vector
    features = np.concatenate((h_hist, s_hist, v_hist))

    return features

# Create Laplacian features
def apply_laplacian_pipeline(image_path):

    image = cv2.imread(image_path)

    # Create fruit mask
    mask = create_fruit_mask(
        image
    )

    # Grayscale  + Gaussian blur
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # 8-neighbor Laplacian kernel
    kernel = np.array([
    [-0.5, -1.0, -0.5],
    [-1.0,  6.0, -1.0],
    [-0.5, -1.0, -0.5]
    ], dtype=np.float32)

    # Apply convolution
    laplacian = cv2.filter2D(
        gray.astype(np.float32),
        cv2.CV_32F,
        kernel
    )

    # Keep only fruit-region responses
    masked_laplacian = np.where(
        mask > 0,
        laplacian,
        0
    )

    return masked_laplacian, mask

def extract_laplacian_features(image_path):
    masked_laplacian, mask = apply_laplacian_pipeline(image_path)

    # Drop the mask border
    inner = cv2.erode((mask > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if inner.sum() < 50:                      # failed mask, avoid NaNs / percentile errors
        return np.zeros(9, dtype=np.float32)

    fruit_responses = masked_laplacian[inner]
    abs_values = np.abs(fruit_responses)

    features = [
        np.mean(abs_values),
        np.std(fruit_responses),
        np.mean(fruit_responses ** 2),
        np.median(abs_values),
        np.percentile(abs_values, 25),
        np.percentile(abs_values, 75),
        np.percentile(abs_values, 90),
        np.percentile(abs_values, 95),
        np.percentile(abs_values, 99)
    ]
    return np.array(features, dtype=np.float32)


#==============================================================================#
#                           PRE-TRAINED DINO EMBEDDINGS                        #
#==============================================================================#

def compute_pretrained_embeddings(
    image_paths_by_split: list[list[str]],
    model_name: str = "facebook/dinov2-small",
    batch_size: int = 32,
) -> np.ndarray:

    # Load pre-trained model and prepare for inference
    print(f'Loading pre-trained model {model_name}...')
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f'Done! Using device: {device}.')

    embeddings_by_split = []
    for image_paths in image_paths_by_split:

        featurelist = []
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(image_paths), batch_size):
                batch_paths = image_paths[i:i + batch_size]
                imgs = [Image.open(p).convert("RGB") for p in batch_paths]
                inputs = processor(images=imgs, return_tensors="pt").to(device)
                out = model(**inputs)
                featurelist.append(out.pooler_output.cpu().numpy())

        embeddings = np.vstack(featurelist)

        hsv_featurelist = []
        for i in range(0, len(image_paths)):
            hsv = extract_hsv_histogram(image_paths[i])
            hsv_featurelist.append(hsv)
        
        hsv_feature_arr = np.vstack(hsv_featurelist)
        embeddings = np.column_stack((embeddings, hsv_feature_arr))

        laplacian_featurelist = []
        for i in range(0, len(image_paths)):
            laplacian_features = extract_laplacian_features(image_paths[i])
            laplacian_featurelist.append(laplacian_features)

        laplacian_feature_arr = np.vstack(laplacian_featurelist)
        embeddings = np.column_stack((embeddings, laplacian_feature_arr))

        print(embeddings.shape, "in %.1f seconds" % (time.time() - t0))

        embeddings_by_split.append(embeddings)

    return embeddings_by_split



