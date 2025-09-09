# Animal Face Matcher (AI Auto Web-backed)
This Streamlit app accepts a human photo and finds the visually most similar animal by searching the web (Bing Image Search API or Unsplash). It uses CLIP to compute visual embeddings and compares them.

## Features
- No pre-uploaded animal images required.
- Searches web for candidate animal images and compares via CLIP embeddings.
- Optional OpenAI integration to generate a friendly explanation.
- Adjustable "Max species" to trade off speed vs coverage.

## Setup (step-by-step)
1. Create a Python virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows use `venv\\Scripts\\activate`
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Get API keys (choose at least one image source):
   - **Bing Image Search (recommended)**: Create an Azure Bing Search resource and copy the *Key* and *Endpoint*.
     - Endpoint example: `https://<your-resource-name>.cognitiveservices.azure.com`
   - **Unsplash**: Create a developer account and get an Access Key (for lower-volume free searches).

4. (Optional) Get OpenAI API key if you want AI-generated descriptions.

5. Run the app:
   ```bash
   streamlit run app.py
   ```

6. In the sidebar, paste your Bing key & endpoint or Unsplash key, set "Max species" (e.g., 25), then upload a clear front-facing human photo.

## Notes & Limitations
- This app is network-heavy and will download one image per species checked; with 25 species this may take time and bandwidth.
- Bing/Unsplash may return images that are not perfect "animal face portraits". Results depend on the image API responses.
- CLIP measures visual similarity, not biological resemblance — results are playful approximations.
- For production use, consider caching fetched animal images/embeddings to avoid repeated API calls and speed up results.

## Files
- `app.py` — Streamlit app
- `utils.py` — helper functions (CLIP embedding, image search helpers)
- `species.txt` — species names to check
- `requirements.txt` — pip dependencies

Have fun! 🎉
