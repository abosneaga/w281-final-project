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
        print(embeddings.shape, "in %.1f seconds" % (time.time() - t0))
        embeddings_by_split.append(embeddings)

    return embeddings_by_split