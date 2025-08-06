import streamlit as st
from PIL import Image
import torch
from diffusers import StableDiffusionPipeline

# Function to generate image based on user input
# This function is cached to improve performance by storing results
@st.cache_resource
def get_pipeline():
    """Initializes and returns the Stable Diffusion Pipeline."""
    model_id = "runwayml/stable-diffusion-v1-5"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # For CPU usage or if you have limited VRAM, use float32
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    
    sd_pipeline = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
    sd_pipeline = sd_pipeline.to(device)
    return sd_pipeline

def generate_image(description, pipeline):
    """Generates an image using the provided description and pipeline."""
    # To get more logo-like results, we can add modifiers to the prompt.
    prompt = f"{description}, logo, vector, minimalist, 4k"
    
    # Generate image from description
    try:
        images = pipeline(prompt).images
        if images:
            return images[0]
        else:
            return None
    except Exception as e:
        st.error(f"An error occurred during image generation: {e}")
        return None

# --- Streamlit UI ---

# Set the page title and icon
st.set_page_config(page_title="LogoCraft", page_icon="🎨")

st.title("🎨 LogoCraft: AI Logo Generator")
st.write("Welcome to LogoCraft! Describe your brand's identity and values, and let AI design the perfect logo for you.")

# Get user input for the company description
description = st.text_input("Enter a description for your company logo:", placeholder="e.g., a modern tech startup focused on sustainability")

# Generate logo on button click
if st.button("Generate Logo"):
    if description:
        with st.spinner("Generating your logo... this may take a moment!"):
            # Get the pipeline
            sd_pipeline = get_pipeline()
            # Generate the image
            generated_image = generate_image(description, sd_pipeline)
            
            if generated_image:
                st.image(generated_image, caption="Generated Company Logo", use_container_width=True)
            else:
                st.error("Failed to generate image. Please check your input and try again.")
    else:
        st.warning("Please enter a description for your logo.")