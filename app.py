import streamlit as st
from PIL import Image
import io, os, base64, time
from utils import find_best_animal_match, pil_from_bytes
import utils
import openai

st.set_page_config(page_title="Animal Face Matcher (AI Auto)", layout="centered")
st.title("Animal Face Matcher 🐾 — (No pre-uploaded animals)")
st.write("Upload a human photo — the app will search the web for animal faces and find the closest match. "\
         "You MUST provide a Bing Image Search (Azure) or Unsplash API key in the sidebar. OpenAI key is optional for descriptions.")

# Sidebar keys
st.sidebar.header("API keys & options")
bing_key = st.sidebar.text_input("Bing Image Search Key (Azure)", type="password")
bing_endpoint = st.sidebar.text_input("Bing Endpoint (e.g. https://<your-resource>.cognitiveservices.azure.com)")
unsplash_key = st.sidebar.text_input("Unsplash Access Key (optional)", type="password")
openai_key = st.sidebar.text_input("OpenAI API Key (optional)", type="password")

max_species = st.sidebar.slider("Max species to check (lower = faster)", min_value=5, max_value=50, value=25, step=5)
use_openai = False
if openai_key:
    openai.api_key = openai_key
    use_openai = True

uploaded = st.file_uploader("Upload a clear front-facing human photo", type=["jpg","jpeg","png"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Photo", use_column_width=True)
    st.write("Finding the best matching animal... this may take a while depending on `Max species` and your API availability.")
    if not (bing_key and bing_endpoint) and not unsplash_key:
        st.error("Please provide at least Bing (Azure) key+endpoint OR Unsplash Access Key in the sidebar to fetch animal images from the web.")
    else:
        start = time.time()
        species_list = [s.strip() for s in open("species.txt").read().splitlines() if s.strip()]
        with st.spinner("Searching web and comparing... (this can take 30s–2min)"):
            best = find_best_animal_match(image, species_list, bing_key=bing_key or None, bing_endpoint=bing_endpoint or None, unsplash_key=unsplash_key or None, max_species=max_species, verbose=False)
        elapsed = time.time() - start
        if best["species"] is None:
            st.error("No animal images could be fetched/processed. Check your API keys and internet connection.")
        else:
            st.success(f"Best match: **{best['species'].capitalize()}**  — similarity score: {round(best['score'],4)}")
            try:
                b = best["image_bytes"]
                pil = Image.open(io.BytesIO(b))
                st.image(pil, caption=f"Matched animal: {best['species'].capitalize()} — source: {best['image_url']}", use_column_width=True)
            except Exception:
                st.write("Matched species:", best["species"])
            # description
            if use_openai:
                prompt = f"You are a playful art critic. A human face was compared with many animal faces and the top match was '{best['species']}'. "\
                         f"Write a short (2-3 sentence) realistic but friendly explanation why a human might visually resemble that animal, using visual cues (eyes, jaw, face shape, hair). Keep it fun and non-offensive."
                try:
                    resp = openai.ChatCompletion.create(model="gpt-4o-mini", messages=[{"role":"user","content":prompt}], max_tokens=120)
                    desc = resp["choices"][0]["message"]["content"].strip()
                except Exception as e:
                    desc = f"You resemble a {best['species']} — description generation failed: {e}"
            else:
                # simple canned description mapping for many animals (fallback)
                canned = {
                    "fox": "You have sharp, slightly upturned eyes and a pointed chin — features often associated with fox-like faces.",
                    "lion": "A strong jawline and a broad face hint at the majestic presence of a lion.",
                    "owl": "Round, wide-set eyes and a calm gaze give you an owl-like impression.",
                    "elephant": "A broad forehead and strong facial proportions give a gentle, elephantine feel.",
                    "dog": "A friendly smile and expressive eyes make you resemble a dog.",
                    "cat": "A delicate face with almond-shaped eyes gives a cat-like grace."
                }
                desc = canned.get(best["species"].lower(), f"You share visual traits with a {best['species'].capitalize()} — similar face proportions and features.")
            st.markdown("**Why this match?**")
            st.write(desc)
            st.write("---")
            st.write(f"Search + compare finished in {round(elapsed,1)}s. Note: results depend heavily on which images are returned by the image APIs and on CLIP's visual similarity — it's a playful approximation, not a scientific match.")
            st.info("If you'd like better results, increase `Max species`, provide Unsplash key as fallback, or add more species to species.txt.")
