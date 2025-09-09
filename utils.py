import requests, io, os, time
from PIL import Image
import numpy as np
from transformers import CLIPProcessor, CLIPModel
import torch
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# Load CLIP model (cached)
_model = None
_processor = None

def load_clip(model_name="openai/clip-vit-base-patch32"):
    global _model, _processor
    if _model is None:
        _model = CLIPModel.from_pretrained(model_name)
        _processor = CLIPProcessor.from_pretrained(model_name)
    return _model, _processor

def image_to_embedding_pil(pil_image):
    """Return a normalized embedding (numpy) for a PIL image using CLIP."""
    model, processor = load_clip()
    # ensure RGB
    image = pil_image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
    # normalize
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    return image_features.cpu().numpy()[0]

def download_image_bytes(url, timeout=8):
    headers = {"User-Agent": "Mozilla/5.0 (compatible; AnimalFaceMatcher/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.content

def pil_from_bytes(b):
    return Image.open(io.BytesIO(b))

def cosine_sim(a, b):
    return float(cosine_similarity([a], [b])[0][0])

# Bing Image Search (Azure) helper - user must provide key & endpoint
def bing_image_search(query, bing_key, bing_endpoint, count=1):
    """
    Returns list of image result dicts from Bing Image Search API.
    Requires Azure Bing Image Search resource (key and endpoint).
    """
    search_url = bing_endpoint.rstrip("/") + "/v7.0/images/search"
    headers = {"Ocp-Apim-Subscription-Key": bing_key}
    params = {"q": query, "count": count, "safeSearch": "Moderate"}
    r = requests.get(search_url, headers=headers, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()
    return data.get("value", [])

# Unsplash search fallback - requires ACCESS KEY
def unsplash_search(query, access_key, per_page=1):
    url = "https://api.unsplash.com/search/photos"
    params = {"query": query, "per_page": per_page}
    headers = {"Authorization": f"Client-ID {access_key}"}
    r = requests.get(url, headers=headers, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()
    results = []
    for item in data.get("results", []):
        img = {"contentUrl": item["urls"]["regular"], "name": item.get("alt_description") or item.get("description") or query}
        results.append(img)
    return results

def find_best_animal_match(human_pil, species_list, bing_key=None, bing_endpoint=None, unsplash_key=None, max_species=None, verbose=False):
    """
    For each species in species_list, try to fetch a representative image (Bing -> Unsplash),
    compute CLIP embedding and compare to human image embedding. Returns best match dict.
    Note: This is network-heavy and may be slow for many species.
    """
    model, processor = load_clip()
    human_emb = image_to_embedding_pil(human_pil)
    best = {"species": None, "score": -1, "image_bytes": None, "image_url": None}
    species_to_check = species_list if max_species is None else species_list[:max_species]
    for sp in tqdm(species_to_check, desc="species loop"):
        imgs = []
        # try bing
        try:
            if bing_key and bing_endpoint:
                res = bing_image_search(sp + " face portrait front close-up", bing_key, bing_endpoint, count=1)
                for r in res:
                    imgs.append({"url": r.get("contentUrl"), "name": r.get("name")})
        except Exception as e:
            if verbose:
                print("Bing search failed for", sp, ":", e)
        # try unsplash
        if not imgs and unsplash_key:
            try:
                res = unsplash_search(sp + " face portrait", unsplash_key, per_page=1)
                for r in res:
                    imgs.append({"url": r.get("contentUrl"), "name": r.get("name")})
            except Exception as e:
                if verbose:
                    print("Unsplash failed for", sp, ":", e)
        # if still no imgs, skip
        if not imgs:
            continue
        # download top image and compute embedding
        for it in imgs:
            try:
                b = download_image_bytes(it["url"])
                pil = pil_from_bytes(b)
                emb = image_to_embedding_pil(pil)
                score = cosine_sim(human_emb, emb)
                if score > best["score"]:
                    best = {"species": sp, "score": float(score), "image_bytes": b, "image_url": it["url"]}
            except Exception as e:
                if verbose:
                    print("Failed to process image for", sp, ":", e)
                continue
        # polite wait
        time.sleep(0.1)
    return best
