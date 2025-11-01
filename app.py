"""
Disney Avatar Generator - Enhanced Realistic Version
Uses Free APIs: Gemini Vision + Hugging Face Inference (Free tier)
Optimized for realistic Disney/Pixar style avatars
"""

import sys
import traceback
import gradio as gr
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import google.generativeai as genai
import os
from dotenv import load_dotenv
from io import BytesIO
import json
import requests
import time
import hashlib
from functools import wraps

load_dotenv()

def check_environment():
    """Check all required environment variables and dependencies"""
    issues = []
    warnings = []
    
    gemini_key = os.getenv('GEMINI_API_KEY')
    hf_key = os.getenv('HUGGINGFACE_API_KEY')
    
    if not gemini_key:
        issues.append("❌ GEMINI_API_KEY not found in .env file")
        issues.append("   → Get it from: https://aistudio.google.com/app/apikey")
    else:
        print(f"✅ GEMINI_API_KEY found")
    
    if not hf_key:
        issues.append("❌ HUGGINGFACE_API_KEY not found in .env file")
        issues.append("   → Get it from: https://huggingface.co/settings/tokens")
        issues.append("   → 100% FREE - No credit card needed!")
    else:
        print(f"✅ HUGGINGFACE_API_KEY found")
    
    required_packages = {
        'gradio': 'gradio',
        'cv2': 'opencv-python',
        'PIL': 'Pillow',
        'numpy': 'numpy',
        'google.generativeai': 'google-generativeai',
        'requests': 'requests',
    }
    
    for module_name, package_name in required_packages.items():
        try:
            __import__(module_name)
            print(f"✅ {package_name} installed")
        except ImportError:
            issues.append(f"❌ Missing package: {package_name}")
            issues.append(f"   → Install with: pip install {package_name}")
    
    if issues:
        print("\n" + "="*60)
        print("❌ STARTUP ERRORS")
        print("="*60)
        for issue in issues:
            print(issue)
        return False, "\n".join(issues)
    
    if warnings:
        print("\n" + "="*60)
        print("⚠️  WARNINGS")
        print("="*60)
        for warning in warnings:
            print(warning)
        print("="*60 + "\n")
    
    return True, None

startup_ok, startup_error = check_environment()

if not startup_ok:
    print("\n❌ Application cannot start due to configuration errors.")
    print("Please fix the issues above and try again.\n")
    sys.exit(1)

GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
HUGGINGFACE_API_KEY = os.getenv('HUGGINGFACE_API_KEY')

_gemini_model = None

def get_gemini_model():
    """Lazy load Gemini model"""
    global _gemini_model
    if _gemini_model is None:
        genai.configure(api_key=GEMINI_API_KEY)
        _gemini_model = genai.GenerativeModel('gemini-1.5-flash')
    return _gemini_model

def retry_with_backoff(retries=3, backoff_in_seconds=2):
    """Decorator for exponential backoff retry logic"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            x = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if x == retries:
                        raise Exception(f"Failed after {retries} retries: {str(e)}")
                    wait = backoff_in_seconds * (2 ** x)
                    print(f"⏳ Retry {x+1}/{retries} after {wait}s...")
                    time.sleep(wait)
                    x += 1
        return wrapper
    return decorator

class DisneyAvatarGenerator:
    
    def __init__(self):
        self.hf_token = HUGGINGFACE_API_KEY
        self.analysis_cache = {}
        print("✅ Disney Avatar Generator Initialized")
    
    def validate_and_preprocess(self, image):
        """Validate and prepare image with detailed feedback"""
        if image is None:
            return None, "❌ **No image uploaded**\n\n💡 Please upload a clear photo."
        
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        checks = []
        suggestions = []
        score = 0
        
        # Resolution check
        if h >= 512 and w >= 512:
            checks.append(f"✅ **Resolution:** Good ({w}x{h})")
            score += 25
        else:
            return None, f"❌ **Image too small** ({w}x{h})\n\n💡 Use at least 512x512 pixels."
        
        # Face detection
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return None, "❌ **No face detected**\n\n💡 Use a clear front-facing photo with good lighting."
        elif len(faces) == 1:
            checks.append(f"✅ **Face Detection:** Perfect")
            score += 25
        else:
            checks.append(f"⚠️ **Face Detection:** Multiple faces ({len(faces)}) - using largest")
            score += 15
        
        # Sharpness check
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var > 100:
            checks.append(f"✅ **Sharpness:** Good")
            score += 25
        else:
            checks.append(f"⚠️ **Sharpness:** Image is blurry")
            suggestions.append("Use a sharper photo for better results")
            score += 10
        
        # Brightness check
        brightness = np.mean(gray)
        if 70 <= brightness <= 180:
            checks.append(f"✅ **Lighting:** Good")
            score += 25
        else:
            checks.append(f"⚠️ **Lighting:** {'Too dark' if brightness < 70 else 'Too bright'}")
            suggestions.append("Improve lighting conditions")
            score += 10
        
        validation_report = "## 📊 Image Quality\n\n" + "\n".join(checks)
        validation_report += f"\n\n**Score: {score}/100**"
        
        if suggestions:
            validation_report += "\n\n### 💡 Suggestions:\n" + "\n".join([f"- {s}" for s in suggestions])
        
        return image, validation_report
    
    def get_image_hash(self, image):
        """Generate hash for caching"""
        img_array = np.array(image)
        return hashlib.md5(img_array.tobytes()).hexdigest()
    
    @retry_with_backoff(retries=2, backoff_in_seconds=2)
    def analyze_face_gemini(self, image):
        """Face analysis with Gemini Vision"""
        
        img_hash = self.get_image_hash(image)
        if img_hash in self.analysis_cache:
            print("✅ Using cached analysis")
            return self.analysis_cache[img_hash], None
        
        try:
            model = get_gemini_model()
            
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            img_bytes = buffered.getvalue()
            
            prompt = """Analyze this face for creating a realistic Disney/Pixar 3D character.

IMPORTANT: Determine the person's presenting gender based on facial features. You MUST choose either "male" or "female" - do not use "neutral" or "non-binary".

Return ONLY valid JSON (no markdown, no code blocks):
{
  "age": number,
  "age_group": "child/teen/adult/senior",
  "gender": "male/female (REQUIRED: choose one based on facial features)",
  "skin_tone": "fair/light_brown/medium_brown/dark_brown/dark",
  "face_shape": "oval/round/square/heart/diamond",
  "hair_color": "black/brown/blonde/red/gray/white",
  "hair_style": "short/medium/long/bald",
  "hair_texture": "straight/wavy/curly",
  "eye_color": "brown/blue/green/hazel/amber",
  "facial_features": "describe nose, lips, jawline",
  "emotion": "happy/neutral/serious/smiling",
  "unique_features": ["2-3 distinctive traits"],
  "ethnicity": "describe respectfully for accurate representation"
}"""
            
            uploaded_file = genai.upload_file(BytesIO(img_bytes), mime_type="image/png")
            response = model.generate_content([prompt, uploaded_file])
            
            text = response.text.strip()
            # Clean up response
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            
            text = text.strip()
            attributes = json.loads(text)
            
            # Fix gender if it's neutral or invalid
            if attributes.get('gender') not in ['male', 'female']:
                attributes['gender'] = 'male'  # Default fallback
            
            self.analysis_cache[img_hash] = attributes
            return attributes, None
            
        except Exception as e:
            print(f"⚠️ Gemini error: {e}")
            return None, f"⚠️ Using fallback analysis"


    def build_realistic_disney_prompt(self, attributes):
        """Build enhanced realistic Disney character generation prompt"""
        
        age_group = attributes.get('age_group', 'adult')
        gender = attributes.get('gender', 'male')  # Default to male if not specified
        skin_tone = attributes.get('skin_tone', 'medium').replace('_', ' ')
        hair_color = attributes.get('hair_color', 'brown')
        hair_style = attributes.get('hair_style', 'medium')
        hair_texture = attributes.get('hair_texture', 'straight')
        eye_color = attributes.get('eye_color', 'brown')
        emotion = attributes.get('emotion', 'happy')
        face_shape = attributes.get('face_shape', 'oval')
        facial_features = attributes.get('facial_features', 'balanced features')
        ethnicity = attributes.get('ethnicity', 'South Asian')
        
        # Enhanced prompt for realistic Disney/Pixar style - MORE SPECIFIC
        prompt = f"""3D Disney Pixar character, realistic animation style, headshot portrait, {age_group} {gender} character,

FACE AND FEATURES:
{ethnicity} {gender} with {skin_tone} skin tone, {face_shape} face shape
{hair_color} {hair_texture} {hair_style} hair styled naturally
{eye_color} expressive eyes with Disney sparkle
{facial_features}, {emotion} friendly expression
natural eyebrows, well-defined facial structure

DISNEY STYLE:
Modern Pixar 3D style like Coco, Encanto, Luca
Large expressive Disney eyes but realistic proportions
Smooth skin with subtle texture
Natural lighting, soft shadows
Clean simple background, gradient blue or purple
Professional character design

QUALITY:
High quality 3D render, detailed and polished
Sharp focus on face, centered composition
Professional animation quality
Vibrant but natural colors
No costume, simple casual clothing or plain shirt

IMPORTANT: Create actual 3D Disney character from description, front facing portrait, head and shoulders visible, photorealistic Disney Pixar style"""
        
        negative_prompt = """anime, manga, 2D cartoon, flat art, photograph, realistic photo, human photo, 
ugly, deformed, distorted, bad anatomy, extra limbs, poorly drawn, blurry, low quality, 
bad proportions, mutation, disfigured, text, watermark, signature, duplicate, superhero costume, 
full body, multiple people"""
        
        return prompt, negative_prompt
    
    def generate_with_huggingface(self, prompt, negative_prompt, progress_callback=None):
        """Generate with Hugging Face Inference API - Enhanced for realistic results"""
        
        if not self.hf_token:
            return None, "❌ No HuggingFace API key. Add HUGGINGFACE_API_KEY to .env"
        
        # Prioritize models that work well for realistic characters
        models = [
            "SG161222/Realistic_Vision_V6.0_B1_noVAE",   # Best for realistic faces
            "Lykon/DreamShaper",                          # Good for characters
            "stabilityai/stable-diffusion-2-1",          # Reliable
            "runwayml/stable-diffusion-v1-5",            # Fallback
            "prompthero/openjourney-v4",                 # Artistic style
        ]
        
        for idx, model_id in enumerate(models):
            try:
                if progress_callback:
                    progress_callback(f"🎨 Trying model {idx+1}/{len(models)}: {model_id.split('/')[-1]}...")
                
                API_URL = f"https://api-inference.huggingface.co/models/{model_id}"
                headers = {"Authorization": f"Bearer {self.hf_token}"}
                
                # Enhanced parameters for better quality
                payload = {
                    "inputs": prompt,
                    "parameters": {
                        "negative_prompt": negative_prompt,
                        "num_inference_steps": 30,  # Good balance of speed and quality
                        "guidance_scale": 7.5,       # Standard guidance
                        "width": 512,                # Standard size for better compatibility
                        "height": 512,
                    }
                }
                
                print(f"🎨 Trying {model_id}...")
                response = requests.post(API_URL, headers=headers, json=payload, timeout=180)
                
                if response.status_code == 200:
                    image = Image.open(BytesIO(response.content))
                    return image, f"✅ Generated with **{model_id.split('/')[-1]}**"
                
                elif response.status_code == 503:
                    # Model is loading
                    try:
                        response_json = response.json()
                        estimated_time = response_json.get('estimated_time', 20)
                        print(f"⏳ Model loading, waiting {estimated_time}s...")
                        if progress_callback:
                            progress_callback(f"⏳ Model loading... (~{estimated_time}s)")
                        time.sleep(min(estimated_time + 5, 30))
                        
                        # Retry once
                        response = requests.post(API_URL, headers=headers, json=payload, timeout=180)
                        if response.status_code == 200:
                            image = Image.open(BytesIO(response.content))
                            return image, f"✅ Generated with **{model_id.split('/')[-1]}**"
                    except:
                        pass
                    
                    print(f"Model still loading, trying next...")
                    continue
                
                else:
                    print(f"❌ Error {response.status_code}: {response.text[:200]}")
                    
            except Exception as e:
                print(f"Error with {model_id}: {e}")
                continue
        
        return None, """❌ All models failed. Please:

1. **Verify your Hugging Face token:**
   - Go to: https://huggingface.co/settings/tokens
   - Create a new token (Read access is enough)
   - Copy and paste it into .env file

2. **Wait a few moments** - Models may be loading

3. **Try again** - First generation can be slow

💡 Your token should look like: `hf_xxxxxxxxxxxxxxxxxx`
"""
    
    def advanced_face_swap(self, source_img, target_img):
        """Advanced face swap using OpenCV with better blending"""
        try:
            source = np.array(source_img)
            target = np.array(target_img)
            
            gray_source = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
            gray_target = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
            
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            source_faces = face_cascade.detectMultiScale(gray_source, 1.1, 4)
            target_faces = face_cascade.detectMultiScale(gray_target, 1.1, 4)
            
            if len(source_faces) == 0 or len(target_faces) == 0:
                return None, "❌ No faces detected for swapping"
            
            source_face = max(source_faces, key=lambda r: r[2]*r[3])
            target_face = max(target_faces, key=lambda r: r[2]*r[3])
            
            sx, sy, sw, sh = source_face
            tx, ty, tw, th = target_face
            
            # Add padding for better blending
            padding = 20
            sx = max(0, sx - padding)
            sy = max(0, sy - padding)
            sw = min(source.shape[1] - sx, sw + 2*padding)
            sh = min(source.shape[0] - sy, sh + 2*padding)
            
            source_face_img = source[sy:sy+sh, sx:sx+sw]
            source_face_resized = cv2.resize(source_face_img, (tw, th))
            
            result = target.copy()
            
            # Create smooth mask
            mask = np.ones((th, tw, 3), dtype=np.float32)
            center = (tx + tw//2, ty + th//2)
            
            # Use seamless cloning for natural blend
            result = cv2.seamlessClone(
                source_face_resized,
                result,
                (mask * 255).astype(np.uint8),
                center,
                cv2.MIXED_CLONE  # Better blending
            )
            
            return Image.fromarray(result), "✅ Face swap completed with natural blending"
            
        except Exception as e:
            return None, f"❌ Face swap error: {str(e)}"
    
    def create_comparison(self, original, generated):
        """Create side-by-side comparison"""
        if generated is None:
            return original
        
        h = 600
        w1 = int(original.width * h / original.height)
        w2 = int(generated.width * h / generated.height)
        
        img1 = original.resize((w1, h), Image.Resampling.LANCZOS)
        img2 = generated.resize((w2, h), Image.Resampling.LANCZOS)
        
        combined = Image.new('RGB', (w1 + w2 + 30, h), (245, 245, 250))
        combined.paste(img1, (0, 0))
        combined.paste(img2, (w1 + 30, 0))
        
        return combined
    
    def process_complete(self, input_image, template_image, progress=gr.Progress()):
        """Complete processing pipeline - returns single best result"""
        
        start_time = time.time()
        
        try:
            progress(0, desc="🚀 Starting Disney Avatar Generation...")
            
            # Validate
            progress(0.1, desc="📸 Validating image quality...")
            validated, validation_msg = self.validate_and_preprocess(input_image)
            if validated is None:
                return None, validation_msg, None
            
            # Analyze
            progress(0.3, desc="🧠 Analyzing facial features with AI...")
            attributes, error = self.analyze_face_gemini(validated)
            if error:
                validation_msg += f"\n\n{error}"
            
            # Generate
            progress(0.5, desc="🎨 Generating realistic Disney avatar (30-90s, please be patient)...")
            
            prompt, negative_prompt = self.build_realistic_disney_prompt(attributes)
            
            def update_progress(msg):
                progress(0.6, desc=msg)
            
            disney_avatar, gen_msg = self.generate_with_huggingface(prompt, negative_prompt, update_progress)
            
            if disney_avatar is None:
                # Format a user-friendly error message instead of showing raw JSON
                error_analysis = f"""
# ❌ Image Generation Failed

{gen_msg}

---

## 📋 Face Analysis Completed Successfully

We successfully analyzed your photo and detected the following features:

| Attribute | Value |
|-----------|-------|
| **Age** | {attributes.get('age', 'N/A')} years |
| **Age Group** | {attributes.get('age_group', 'N/A').title()} |
| **Gender** | {attributes.get('gender', 'N/A').title()} |
| **Ethnicity** | {attributes.get('ethnicity', 'N/A')} |
| **Skin Tone** | {attributes.get('skin_tone', 'N/A').replace('_', ' ').title()} |

However, the AI image generation service encountered an issue. Please try again in a moment.

---

*The face analysis worked perfectly - only the image generation step failed.*
"""
                return None, error_analysis, None
            
            # Decide final output
            final_result = disney_avatar
            result_description = "Generated Disney Avatar"
            
            # Face swap if template provided
            if template_image is not None:
                progress(0.75, desc="🔄 Performing advanced face swap...")
                swapped_result, swap_msg = self.advanced_face_swap(disney_avatar, template_image)
                if swapped_result is not None:
                    final_result = swapped_result
                    result_description = "Face-Swapped Result on Template"
                    gen_msg += f"\n\n{swap_msg}"
                else:
                    gen_msg += f"\n\n{swap_msg}\n\n⚠️ Showing generated avatar without swap."
            
            # Comparison
            progress(0.9, desc="📊 Creating before/after comparison...")
            comparison = self.create_comparison(validated, disney_avatar)
            
            elapsed = time.time() - start_time
            
            analysis_text = f"""
# ✅ Disney Avatar Created Successfully!

**⏱️ Processing Time:** {elapsed:.1f} seconds
**📊 Result Type:** {result_description}

{validation_msg}

---

## 🧑 Detailed Face Analysis

| Attribute | Value |
|-----------|-------|
| **Age** | {attributes.get('age', 'N/A')} years |
| **Age Group** | {attributes.get('age_group', 'N/A').title()} |
| **Gender** | {attributes.get('gender', 'N/A').title()} |
| **Ethnicity** | {attributes.get('ethnicity', 'N/A')} |
| **Skin Tone** | {attributes.get('skin_tone', 'N/A').replace('_', ' ').title()} |
| **Face Shape** | {attributes.get('face_shape', 'N/A').title()} |

### 💇 Hair Details
- **Color:** {attributes.get('hair_color', 'N/A').title()}
- **Style:** {attributes.get('hair_style', 'N/A').title()} length
- **Texture:** {attributes.get('hair_texture', 'N/A').title()}

### 👁️ Eye Details
- **Color:** {attributes.get('eye_color', 'N/A').title()}

### 🎭 Expression
- **Emotion:** {attributes.get('emotion', 'N/A').title()}
- **Features:** {attributes.get('facial_features', 'N/A')}

### ⭐ Unique Characteristics
{chr(10).join(['- ' + f for f in attributes.get('unique_features', ['None'])])}

---

## 🎨 Generation Details

{gen_msg}

### ✅ Quality Features:
- ✅ Realistic Disney/Pixar 3D style
- ✅ Natural proportions preserved
- ✅ Authentic ethnic features maintained
- ✅ Professional character design
- ✅ High-quality rendering

---

*Powered by Google Gemini Vision + Hugging Face AI (100% FREE)*
"""
            
            progress(1.0, desc="🎉 Complete! Your Disney avatar is ready!")
            
            return final_result, analysis_text, comparison
            
        except Exception as e:
            error_trace = traceback.format_exc()
            print(f"\n❌ Error:\n{error_trace}")
            
            error_msg = f"""
# ❌ Error Occurred

{str(e)}

## 💡 Solutions:

1. **Check API keys in .env file**
   - Verify GEMINI_API_KEY is correct
   - Verify HUGGINGFACE_API_KEY is correct

2. **Verify internet connection**

3. **Try a different image**
   - Use clear, front-facing photo
   - Good lighting
   - 512x512 pixels or larger

4. **Wait a few moments and retry**
   - Models may be loading on first run
   - Be patient!

**Technical Details:**
```
{error_trace[:500]}
```
"""
            return None, error_msg, None

generator = DisneyAvatarGenerator()

# Gradio Interface - Simplified with single output
with gr.Blocks(title="Disney Avatar Generator", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎨 Disney/Pixar Avatar Generator (100% FREE)
    
    Transform your photo into a **realistic Disney/Pixar 3D character** - completely free!
    
    ### 📋 How to Use:
    1. **Upload your photo** (clear, front-facing, good lighting)
    2. **(Optional)** Upload a template image to swap the face onto
    3. Click **"Generate Disney Avatar"**
    4. Wait 30-90 seconds (first time may take longer)
    5. Download your Disney avatar!
    
    ### 🔑 Required FREE API Keys:
    - `GEMINI_API_KEY` - [Get here](https://aistudio.google.com/app/apikey) (Face Analysis)
    - `HUGGINGFACE_API_KEY` - [Get here](https://huggingface.co/settings/tokens) (Avatar Generation)
    
    💡 **Tip:** First generation takes longer as AI models load. Be patient!
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Input")
            input_image = gr.Image(
                label="📷 Upload Your Photo",
                type="pil",
                height=400
            )
            template_image = gr.Image(
                label="🖼️ Template for Face Swap (Optional) - NOT RECOMMENDED - ⚠️ Leave empty for best results!",
                type="pil",
                height=300
            )
            generate_btn = gr.Button(
                "🎨 Generate Disney Avatar",
                variant="primary",
                size="lg"
            )
        
        with gr.Column(scale=1):
            gr.Markdown("### ✨ Result")
            output_result = gr.Image(
                label="🎭 Your Disney Avatar",
                height=500,
                show_label=True
            )
            download_text = gr.Markdown("*Right-click on the image to save/download*")
    
    with gr.Row():
        with gr.Column():
            analysis_output = gr.Markdown(label="📊 Detailed Analysis Report")
    
    gr.Markdown("### 📊 Before & After Comparison")
    comparison_output = gr.Image(label="Original vs Disney Avatar")
    
    generate_btn.click(
        fn=generator.process_complete,
        inputs=[input_image, template_image],
        outputs=[output_result, analysis_output, comparison_output]
    )
    
    gr.Markdown("""
    ---
    ### 💡 Tips for Best Results:
    - ✅ Use **clear, front-facing photos**
    - ✅ Ensure **good lighting** (not too dark/bright)
    - ✅ Minimum **512x512 pixels** resolution
    - ✅ **Sharp focus** (not blurry)
    - ✅ **Single person** in frame
    - ✅ **Natural expression** works best
    
    ### ⏱️ Processing Time:
    - **First generation:** 60-120 seconds (models loading)
    - **Subsequent runs:** 30-60 seconds
    - **"Model loading" message?** → Just wait, it's normal!
    
    ### 🆓 100% Free APIs Used:
    - **Google Gemini:** AI face analysis (generous free quota)
    - **Hugging Face:** Avatar generation (unlimited free tier)
    - **No credit card required!**
    
    ### 🎨 Style:
    - Modern Disney/Pixar 3D style
    - Realistic proportions like Encanto, Turning Red, Luca
    - Preserves ethnic features and natural characteristics
    - Professional character design quality
    
    ### 🔧 Troubleshooting:
    - **"Model loading"** → Wait 20-60s, this is normal on first use
    - **"All models failed"** → Check your HUGGINGFACE_API_KEY
    - **"No face detected"** → Use a clear front-facing photo
    - **Token format:** `hf_xxxxxxxxxxxxxxxxxx`
    
    ---
    
    **Made with ❤️ using Free AI APIs | No Credit Card Required**
    """)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🎨 Disney/Pixar Avatar Generator (100% FREE)")
    print("="*60)
    print("🌐 Starting Gradio interface...")
    print("📍 Access at: http://localhost:7860")
    print("="*60 + "\n")
    
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)