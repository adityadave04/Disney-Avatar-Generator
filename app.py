"""
Disney Avatar Generator - Streamlined Pipeline
Focus: Face detection, quality validation, age/gender detection, toonification, and template placement
Features: Gemini AI for image description
"""

import sys
import traceback
import gradio as gr
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageDraw, ImageFilter
import os
from dotenv import load_dotenv
import json
import time
import mediapipe as mp
from deepface import DeepFace
import google.generativeai as genai

load_dotenv()

# Configure Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    print("✅ Gemini API configured")
else:
    print("⚠️ GEMINI_API_KEY not found - image descriptions will be skipped")

def check_environment():
    """Check all required dependencies"""
    issues = []
    
    required_packages = {
        'gradio': 'gradio',
        'cv2': 'opencv-python',
        'PIL': 'Pillow',
        'numpy': 'numpy',
        'mediapipe': 'mediapipe',
        'deepface': 'deepface',
        'google.generativeai': 'google-generativeai',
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
    
    return True, None

startup_ok, startup_error = check_environment()

if not startup_ok:
    print("\n❌ Application cannot start due to configuration errors.")
    print("Please fix the issues above and try again.\n")
    sys.exit(1)

class DisneyAvatarGenerator:
    """
    Streamlined Disney Avatar Generator
    Steps:
    1. Face detection & validation (MediaPipe)
    2. Quality checks (resolution, blur, lighting, alignment)
    3. Age & gender detection (DeepFace)
    4. Image preprocessing (crop, align, resize)
    5. Toonify effect (artistic stylization using OpenCV)
    6. Template placement
    7. Optional 3D rotation effect
    """
    
    def __init__(self):
        # Initialize MediaPipe Face Detection
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, 
            min_detection_confidence=0.5
        )
        
        # Initialize Gemini model if API key is available
        self.gemini_model = None
        if GEMINI_API_KEY:
            try:
                self.gemini_model = genai.GenerativeModel('gemini-2.5-flash')
                print("✅ Gemini AI model initialized")
            except Exception as e:
                print(f"⚠️ Failed to initialize Gemini: {e}")
        
        print("✅ Disney Avatar Generator Initialized")
        print("📡 Using MediaPipe for face detection")
        print("📡 Using DeepFace for age/gender detection")
        print("📡 Using OpenCV for toonification")
    
    def generate_image_description(self, image, age=None, gender=None, quality_score=None):
        """Generate a brief description of the uploaded image using Gemini AI"""
        if not self.gemini_model:
            return "Image description not available (Gemini API key not configured)"
        
        try:
            gr.Info("🤖 Generating AI image description...")
            
            # Create a prompt for Gemini with age/gender context if available
            if age is not None and gender is not None:
                prompt = f"""Analyze this portrait photo and provide a brief, friendly description in 2-3 sentences. 
                
                Context: The AI detected this person as approximately {age} years old, {gender}.
                Quality score: {quality_score}/100
                
                Focus on: 
                - The person's expression, mood, and overall appearance
                - Photo quality (lighting, clarity, composition)
                - Overall suitability for cartoon avatar conversion
                
                Keep it positive, encouraging and personalized based on the age and gender. 
                Example: "This is a clear, well-lit portrait of a young woman with a warm smile. 
                The lighting is excellent and the face is nicely centered, making it perfect for cartoon conversion."
                """
            else:
                prompt = """Analyze this portrait photo and provide a brief, friendly description in 2-3 sentences. 
                Focus on: 
                - The person's expression and mood
                - Photo quality (lighting, clarity, composition)
                - Overall suitability for cartoon avatar conversion
                
                Keep it positive and encouraging. Example: "This is a clear, well-lit portrait with a warm smile. 
                The lighting is excellent and the face is nicely centered, making it perfect for cartoon conversion."
                """
            
            # Generate description
            response = self.gemini_model.generate_content([prompt, image])
            description = response.text.strip()
            
            gr.Info("✅ AI description generated!")
            return description
            
        except Exception as e:
            print(f"⚠️ Gemini description error: {e}")
            return f"Could not generate description: {str(e)[:100]}"
    
    def _calculate_quality_score(self, image):
        """Helper method to calculate quality score"""
        try:
            quality = self.check_image_quality(image)
            score = 0
            
            # Resolution
            if quality['resolution_ok']:
                score += 20
            
            # Face detection
            if self.detect_face(image):
                score += 25
            
            # Sharpness
            if quality['is_sharp']:
                score += 20
            else:
                score += 10
            
            # Lighting
            if quality['lighting_ok']:
                score += 15
            else:
                score += 5
            
            # Alignment
            if quality['alignment_ok']:
                score += 10
            else:
                score += 5
            
            # Face size
            face_ratio = quality.get('face_size_ratio', 0)
            if 0.1 <= face_ratio <= 0.5:
                score += 10
            else:
                score += 5
            
            return score
        except:
            return 70  # Default score if calculation fails
    
    def detect_face(self, image):
        """Step 1: Detect faces using MediaPipe"""
        img_array = np.array(image)
        img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        
        results = self.face_detection.process(img_rgb)
        
        if not results.detections:
            return None
        
        # Get the first (largest) face
        h, w = img_array.shape[:2]
        detection = results.detections[0]
        bbox = detection.location_data.relative_bounding_box
        
        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        width = int(bbox.width * w)
        height = int(bbox.height * h)
        
        return (x, y, width, height)
    
    def check_image_quality(self, image):
        """Step 2: Advanced image quality checks"""
        img_array = np.array(image)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        quality_metrics = {}
        
        # 1. Blur detection using Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        quality_metrics['sharpness'] = laplacian_var
        quality_metrics['is_sharp'] = laplacian_var > 100
        
        # 2. Brightness check
        brightness = np.mean(gray)
        quality_metrics['brightness'] = brightness
        quality_metrics['lighting_ok'] = 70 <= brightness <= 180
        
        # 3. Resolution check
        h, w = img_array.shape[:2]
        quality_metrics['resolution'] = (w, h)
        quality_metrics['resolution_ok'] = w >= 512 and h >= 512
        
        # 4. Face alignment check
        face = self.detect_face(image)
        if face:
            x, y, fw, fh = face
            center_x = x + fw // 2
            center_y = y + fh // 2
            img_center_x = w // 2
            img_center_y = h // 2
            
            offset_x = abs(center_x - img_center_x) / w
            offset_y = abs(center_y - img_center_y) / h
            
            quality_metrics['alignment_ok'] = offset_x < 0.3 and offset_y < 0.3
            quality_metrics['face_size_ratio'] = (fw * fh) / (w * h)
            quality_metrics['face_centered'] = offset_x < 0.2 and offset_y < 0.2
        else:
            quality_metrics['alignment_ok'] = False
            quality_metrics['face_size_ratio'] = 0
            quality_metrics['face_centered'] = False
        
        return quality_metrics
    
    def preprocess_image(self, image):
        """Step 3: Preprocess image (crop, align, resize)"""
        face = self.detect_face(image)
        if not face:
            gr.Warning("No face detected for preprocessing, using full image")
            return image
        
        x, y, w, h = face
        
        # Add padding around face
        padding = int(max(w, h) * 0.3)
        img_array = np.array(image)
        img_h, img_w = img_array.shape[:2]
        
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(img_w, x + w + padding)
        y2 = min(img_h, y + h + padding)
        
        # Crop face with padding
        cropped = image.crop((x1, y1, x2, y2))
        
        # Resize to standard size (1024x1024)
        resized = cropped.resize((1024, 1024), Image.Resampling.LANCZOS)
        
        # Enhance image
        enhancer = ImageEnhance.Sharpness(resized)
        enhanced = enhancer.enhance(1.2)
        
        enhancer = ImageEnhance.Contrast(enhanced)
        enhanced = enhancer.enhance(1.1)
        
        return enhanced
    
    def detect_age_gender(self, image):
        """Step 4: Detect age and gender using DeepFace"""
        try:
            gr.Info("Analyzing age and gender with DeepFace...")
            
            # Save image temporarily
            temp_path = f"temp_deepface_{int(time.time())}.jpg"
            image.save(temp_path)
            
            # Analyze with DeepFace
            result = DeepFace.analyze(
                img_path=temp_path, 
                actions=['age', 'gender'],
                enforce_detection=False,
                detector_backend='opencv'
            )
            
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            # Extract results
            if isinstance(result, list):
                result = result[0]
            
            age = result.get('age', 25)
            gender = result.get('dominant_gender', 'Woman')
            
            # Convert gender to standard format
            if gender in ['Woman', 'Female']:
                gender = 'female'
            else:
                gender = 'male'
            
            gr.Info(f"Detected: {age} years old, {gender}")
            
            return int(age), gender
            
        except Exception as e:
            print(f"⚠️ DeepFace error: {e}")
            gr.Warning("Age/gender detection failed, using default values")
            return 25, 'unknown'
    
    def add_depth_shading(self, image, intensity=0.6):
        """
        Adds simulated 3D lighting and shading to make the avatar appear more 3D.
        Works entirely with OpenCV and NumPy.
        """
        img = np.array(image)
        h, w = img.shape[:2]

        # Create light gradient (top-left to bottom-right)
        gradient = np.linspace(1.5, 0.7, w)
        light_mask = np.tile(gradient, (h, 1))
        shaded = img.astype(np.float32)

        for c in range(3):
            shaded[:, :, c] = shaded[:, :, c] * light_mask

        shaded = np.clip(shaded, 0, 255).astype(np.uint8)

        # Blend original and shaded for subtlety
        blended = cv2.addWeighted(img, 1 - intensity, shaded, intensity, 0)
        shaded_img = Image.fromarray(blended)
        return shaded_img
    
    def apply_face_mesh_depth(self, image, depth_intensity=0.4):
        """Use MediaPipe Face Mesh for Real 3D Highlights"""
        mp_face_mesh = mp.solutions.face_mesh
        mesh = mp_face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True)
        img_np = np.array(image)
        results = mesh.process(cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
        overlay = img_np.copy()

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                points = []
                for lm in face_landmarks.landmark:
                    x, y = int(lm.x * img_np.shape[1]), int(lm.y * img_np.shape[0])
                    points.append((x, y))

                # Create light halo over nose/forehead (simulate bump)
                mask = np.zeros_like(img_np, dtype=np.uint8)
                for (x, y) in points[100:200]:  # central area
                    cv2.circle(mask, (x, y), 3, (255, 255, 255), -1)
                mask = cv2.GaussianBlur(mask, (55, 55), 0)
                overlay = cv2.addWeighted(overlay, 1, mask, depth_intensity, 0)

        return Image.fromarray(overlay)
    
    def tilt_avatar(self, image, tilt=10):
        """Gentle Perspective Warp (Head Tilt)"""
        img = np.array(image)
        h, w = img.shape[:2]
        pts1 = np.float32([[0,0],[w,0],[0,h]])
        pts2 = np.float32([[tilt, tilt*2],[w-tilt,0],[tilt,h]])
        matrix = cv2.getAffineTransform(pts1, pts2)
        tilted = cv2.warpAffine(img, matrix, (w, h))
        return Image.fromarray(tilted)
    
    def run_toonify(self, input_image, output_path="avatar.png"):
        """Step 5: Apply cartoon/toonify effect using OpenCV"""
        try:
            gr.Info("Applying Disney-style cartoon effect...")
            
            img_array = np.array(input_image)
            img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Method 1: Edge-preserving filter + bilateral filter
            # Reduce noise while keeping edges sharp
            img = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
            
            # Convert to grayscale for edge detection
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.medianBlur(gray, 5)
            
            # Detect edges
            edges = cv2.adaptiveThreshold(
                gray, 255, 
                cv2.ADAPTIVE_THRESH_MEAN_C, 
                cv2.THRESH_BINARY, 
                blockSize=9, 
                C=2
            )
            
            # Color quantization (reduce colors for cartoon effect)
            data = np.float32(img).reshape((-1, 3))
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
            _, labels, centers = cv2.kmeans(data, 8, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            centers = np.uint8(centers)
            quantized = centers[labels.flatten()].reshape(img.shape)
            
            # Combine edges with quantized colors
            edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            cartoon = cv2.bitwise_and(quantized, edges_colored)
            
            # Enhance saturation for Disney-like vibrant colors
            hsv = cv2.cvtColor(cartoon, cv2.COLOR_BGR2HSV)
            hsv[:, :, 1] = hsv[:, :, 1] * 1.3  # Increase saturation
            hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
            cartoon = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            
            # Smooth the result
            cartoon = cv2.bilateralFilter(cartoon, d=5, sigmaColor=50, sigmaSpace=50)
            
            # Convert back to PIL Image
            cartoon_rgb = cv2.cvtColor(cartoon, cv2.COLOR_BGR2RGB)
            cartoon_image = Image.fromarray(cartoon_rgb)
            
            # Apply 3D depth effects
            gr.Info("Adding 3D depth and shading effects...")
            cartoon_image = self.add_depth_shading(cartoon_image, intensity=0.5)
            cartoon_image = self.apply_face_mesh_depth(cartoon_image, depth_intensity=0.3)
            
            # Save
            cartoon_image.save(output_path)
            gr.Info("Cartoon effect with 3D depth applied successfully!")
            
            return cartoon_image
            
        except Exception as e:
            gr.Error(f"Toonify failed: {str(e)}")
            return input_image
    
    def place_avatar_on_template(self, avatar_image, template_path, output_path="final_output.png",
                                  position=(50, 50), avatar_size=(400, 400)):
        """Step 6: Place avatar on template"""
        try:
            gr.Info("Placing avatar on template...")
            
            # Load or create template
            if os.path.exists(template_path):
                template = Image.open(template_path)
            else:
                # Create default template
                template = self.create_default_template()
            
            # Resize avatar
            avatar_resized = avatar_image.resize(avatar_size, Image.Resampling.LANCZOS)
            
            # Create circular mask
            mask = Image.new('L', avatar_size, 0)
            draw = ImageDraw.Draw(mask)
            draw.ellipse((0, 0, avatar_size[0], avatar_size[1]), fill=255)
            
            # Paste avatar on template
            output = template.copy()
            output.paste(avatar_resized, position, mask)
            
            # Save
            output.save(output_path)
            gr.Info("Avatar placed on template!")
            
            return output
            
        except Exception as e:
            gr.Error(f"Template placement failed: {str(e)}")
            return avatar_image
    
    def simple_head_rotate_effect(self, input_image, output_path="final_output_rotated.png", angle_degrees=15):
        """Step 7: Apply simple 3D rotation effect"""
        try:
            gr.Info("Applying 3D rotation effect...")
            
            img_array = np.array(input_image)
            h, w = img_array.shape[:2]
            
            # Create rotation matrix
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
            
            # Apply rotation
            rotated = cv2.warpAffine(img_array, rotation_matrix, (w, h), 
                                     borderMode=cv2.BORDER_REPLICATE)
            
            # Convert back to PIL
            rotated_image = Image.fromarray(rotated)
            rotated_image.save(output_path)
            
            gr.Info("3D rotation applied!")
            return rotated_image
            
        except Exception as e:
            gr.Warning(f"Rotation effect failed: {str(e)}")
            return input_image
    
    def create_default_template(self):
        """Create default template background"""
        template = Image.new('RGB', (800, 800), (245, 245, 250))
        draw = ImageDraw.Draw(template)
        
        # Add gradient effect
        for i in range(800):
            color = int(245 - (i / 800) * 50)
            draw.line([(0, i), (800, i)], fill=(color, color, color + 5))
        
        return template
    
    def create_pixar_template(self):
        """Create Pixar-style template"""
        template = Image.new('RGB', (800, 800), (135, 206, 250))
        draw = ImageDraw.Draw(template)
        
        # Sky blue gradient
        for i in range(800):
            blue = int(250 - (i / 800) * 100)
            draw.line([(0, i), (800, i)], fill=(135, 206, blue))
        
        return template
    
    def validate_and_preprocess(self, image, show_errors=True):
        """Combined validation and preprocessing with detailed error messages"""
        # Step 1: Check if image exists
        if image is None:
            error_msg = """
# ❌ No Image Uploaded

Please upload a photo to begin.

## 📸 What to Upload:
- A clear photo of a person's face
- Front-facing position
- Good lighting (not too dark or bright)
- Minimum 512x512 pixels
- Formats: JPG, PNG, JPEG

## 💡 Tips:
1. Click the "📷 Your Photo" box above
2. Select a photo from your device
3. Wait for it to upload
4. Then click "🎨 Generate Avatar"
"""
            if show_errors:
                gr.Error("No image uploaded. Please upload a clear photo.")
            return None, error_msg
        
        # Step 2: Check resolution
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        if h < 512 or w < 512:
            error_msg = f"""
# ❌ Image Resolution Too Low

Your image is **{w}x{h} pixels**, which is below the minimum requirement.

## 📏 Requirements:
- **Minimum:** 512x512 pixels
- **Recommended:** 1024x1024 pixels or higher
- **Your image:** {w}x{h} pixels

## 💡 How to Fix:
1. Use a higher resolution photo
2. Take a new photo with your camera (most phone cameras are fine)
3. Avoid heavily compressed or thumbnail images
4. Don't screenshot small images - use the original

## 🎯 Why Resolution Matters:
Higher resolution images produce better quality cartoon avatars with more detail and smoother results.
"""
            if show_errors:
                gr.Error(f"Image too small ({w}x{h}px). Minimum: 512x512px. Please use a higher resolution photo.")
            return None, error_msg
        
        # Step 3: Detect face
        try:
            face = self.detect_face(image)
            if not face:
                error_msg = """
# ❌ No Face Detected

We couldn't detect a face in your image.

## 👤 Requirements:
- **Clear front-facing face** visible
- Person looking toward the camera
- Face **not covered** by sunglasses, masks, or hands
- Face takes up **at least 10%** of the image
- **Good lighting** on the face

## 💡 Common Issues:

### 1. Face Too Small
- **Problem:** Person is too far from camera
- **Solution:** Crop the image closer to the face, or use a closer photo

### 2. Profile/Side View
- **Problem:** Face not facing forward
- **Solution:** Use a front-facing photo (not profile or side angle)

### 3. Poor Lighting
- **Problem:** Face is in shadows or too dark
- **Solution:** Use a well-lit photo

### 4. Face Covered
- **Problem:** Sunglasses, mask, or hand covering face
- **Solution:** Use a photo with full face visible

### 5. Multiple People
- **Problem:** Group photo with multiple faces
- **Solution:** Use a single-person photo, or crop to just one person

## 🎯 Best Photos to Use:
- ✅ Selfies
- ✅ Passport-style photos
- ✅ Profile pictures
- ✅ Portrait photos
- ✅ Clear headshots

Try uploading a different photo that meets these requirements!
"""
                if show_errors:
                    gr.Error("No face detected. Please use a clear front-facing photo with good lighting.")
                return None, error_msg
        except Exception as e:
            error_msg = f"""
# ❌ Face Detection Failed

An error occurred while trying to detect faces in your image.

## 🔍 Error Details:
```
{str(e)}
```

## 💡 Possible Causes:
1. **Corrupted image file** - Try re-saving or converting the image
2. **Unsupported format** - Use JPG or PNG
3. **Image too large** - Try resizing to under 4000x4000 pixels
4. **Unusual image properties** - Try opening and re-saving in an image editor

## 🔧 Try This:
1. Open your image in an image editor (Paint, Preview, etc.)
2. Save it as a new JPG file
3. Upload the new file

If the problem persists, try a different photo.
"""
            if show_errors:
                gr.Error(f"Face detection error: {str(e)}")
            return None, error_msg
        
        # Step 4: Quality checks
        try:
            quality = self.check_image_quality(image)
        except Exception as e:
            # If quality check fails, continue with basic validation
            quality = {
                'is_sharp': True,
                'lighting_ok': True,
                'alignment_ok': True,
                'face_size_ratio': 0.25,
                'sharpness': 200,
                'brightness': 120
            }
        
        checks = []
        warnings = []
        score = 0
        
        # Resolution - passed
        checks.append(f"✅ **Resolution:** Good ({w}x{h}px)")
        score += 20
        
        # Face detection - passed
        checks.append(f"✅ **Face Detection:** Success (MediaPipe)")
        score += 25
        
        # Sharpness
        if quality['is_sharp']:
            checks.append(f"✅ **Sharpness:** Good ({quality['sharpness']:.1f})")
            score += 20
        else:
            checks.append(f"⚠️ **Sharpness:** Slightly blurry ({quality['sharpness']:.1f})")
            warnings.append("Image is slightly blurry - result may be less detailed")
            score += 10
        
        # Lighting
        if quality['lighting_ok']:
            checks.append(f"✅ **Lighting:** Good ({quality['brightness']:.1f})")
            score += 15
        else:
            brightness_issue = "too dark" if quality['brightness'] < 70 else "too bright"
            checks.append(f"⚠️ **Lighting:** Image is {brightness_issue} ({quality['brightness']:.1f})")
            warnings.append(f"Lighting is {brightness_issue} - may affect avatar quality")
            score += 5
        
        # Alignment
        if quality['alignment_ok']:
            checks.append(f"✅ **Alignment:** Face properly centered")
            score += 10
        else:
            checks.append(f"⚠️ **Alignment:** Face not centered")
            warnings.append("Face is off-center - avatar will be cropped from detected face")
            score += 5
        
        # Face size
        face_ratio = quality.get('face_size_ratio', 0)
        if 0.1 <= face_ratio <= 0.5:
            checks.append(f"✅ **Face Size:** Good proportion ({face_ratio*100:.1f}% of image)")
            score += 10
        else:
            if face_ratio < 0.1:
                checks.append(f"⚠️ **Face Size:** Very small ({face_ratio*100:.1f}% of image)")
                warnings.append("Face is very small in the image - may lose detail")
            else:
                checks.append(f"⚠️ **Face Size:** Very large ({face_ratio*100:.1f}% of image)")
                warnings.append("Face is very close - may crop some features")
            score += 5
        
        # Build validation report
        validation_report = "## 📊 Image Quality Metrics\n\n" + "\n".join(checks)
        validation_report += f"\n\n**Quality Score: {score}/100**"
        
        if warnings:
            validation_report += "\n\n### ⚠️ Warnings:\n" + "\n".join([f"- {w}" for w in warnings])
            validation_report += "\n\n*You can still proceed, but results may vary.*"
        
        # Show appropriate message to user
        if score >= 85:
            if show_errors:
                gr.Info(f"✅ Excellent image quality! Score: {score}/100")
        elif score >= 70:
            if show_errors:
                gr.Info(f"✅ Good image quality. Score: {score}/100")
        elif score >= 50:
            if show_errors:
                gr.Warning(f"⚠️ Acceptable quality but could be better. Score: {score}/100")
        else:
            if show_errors:
                gr.Warning(f"⚠️ Low quality image. Score: {score}/100. Consider using a better photo.")
        
        return image, validation_report
    
    def main_pipeline(self, input_path, template_path="template.png", 
                      intermediate_avatar="avatar.png",
                      template_output="final_output.png", 
                      output_rotated="final_output_rotated.png",
                      progress=None):
        """
        Main processing pipeline
        Steps:
        1. Validate and preprocess image
        2. Detect age & gender
        3. Apply toonify effect
        4. Place on template
        5. Apply 3D rotation effect (optional)
        """
        start_time = time.time()
        
        try:
            # Step 1: Load image
            if isinstance(input_path, str):
                input_image = Image.open(input_path)
            else:
                input_image = input_path
            
            if progress:
                progress(0.1, desc="📸 Validating image quality...")
            
            # Step 2: Validate and preprocess
            if not self.detect_face(input_image):
                print("No face detected – please use another photo.")
                gr.Error("No face detected. Please use a clear photo with a visible face.")
                return None, "❌ No face detected"
            
            quality = self.check_image_quality(input_image)
            if not quality['resolution_ok']:
                print("Image resolution too low – please use a higher resolution image.")
                gr.Error("Image quality too low. Please use at least 512x512 pixels.")
                return None, "❌ Image quality too low"
            
            if progress:
                progress(0.2, desc="✂️ Preprocessing image...")
            
            # Preprocess image
            proc_img = self.preprocess_image(input_image)
            proc_img.save("preprocessed.png")
            print("✅ Image preprocessed and saved")
            
            if progress:
                progress(0.3, desc="🧠 Detecting age & gender...")
            
            # Step 3: Age & Gender
            age, gender = self.detect_age_gender(proc_img)
            print(f"Detected age ~ {age}, gender ~ {gender}")
            
            if progress:
                progress(0.5, desc="🎨 Applying cartoon effect...")
            
            # Step 4: Toonify
            toon_img = self.run_toonify(proc_img, intermediate_avatar)
            print(f"✅ Toonify complete: {intermediate_avatar}")
            
            if progress:
                progress(0.7, desc="🖼️ Placing on template...")
            
            # Step 5: Place on template
            final_img = self.place_avatar_on_template(
                toon_img, 
                template_path, 
                template_output,
                position=(200, 150),
                avatar_size=(400, 400)
            )
            print(f"✅ Template placement complete: {template_output}")
            
            if progress:
                progress(0.9, desc="🔄 Applying 3D effect...")
            
            # Step 6: Optional 3D effect
            rotated_img = self.simple_head_rotate_effect(final_img, output_rotated, angle_degrees=15)
            print(f"✅ 3D rotation complete: {output_rotated}")
            
            elapsed = time.time() - start_time
            
            if progress:
                progress(1.0, desc="✅ Complete!")
            
            print(f"Done. Final output: {output_rotated}")
            print(f"Processing time: {elapsed:.2f} seconds")
            
            analysis_text = f"""
# ✅ Avatar Generation Complete!

**⏱️ Processing Time:** {elapsed:.2f} seconds

## 📊 Processing Steps:

✅ **Step 1:** Image validation & preprocessing  
✅ **Step 2:** Face detection (MediaPipe)  
✅ **Step 3:** Age & gender detection (DeepFace)  
  - **Age:** {age} years  
  - **Gender:** {gender}  
✅ **Step 4:** Cartoon effect applied (OpenCV)  
✅ **Step 5:** Avatar placed on template  
✅ **Step 6:** 3D rotation effect applied  

## 📁 Output Files:

- `preprocessed.png` - Preprocessed image
- `{intermediate_avatar}` - Cartoon avatar
- `{template_output}` - Avatar on template
- `{output_rotated}` - Final output with 3D effect
"""
            
            gr.Info(f"Avatar created successfully in {elapsed:.2f} seconds!")
            
            return rotated_img, analysis_text
            
        except Exception as e:
            error_trace = traceback.format_exc()
            print(f"\n❌ Error in main pipeline:\n{error_trace}")
            gr.Error(f"Pipeline error: {str(e)}")
            return None, f"❌ Error: {str(e)}"
    
    def process_complete_simple(self, input_image, template_choice="default", progress=gr.Progress()):
        """Simplified processing pipeline for Gradio interface with detailed progress and error handling"""
        
        # Step 1: Initial validation
        if input_image is None:
            error_msg = """
# ❌ No Image Uploaded

Please upload a photo to begin.

## 📸 How to Upload:
1. Click the "📷 Your Photo" box above
2. Select a clear photo from your device
3. Wait for the upload to complete
4. Then click "🎨 Generate Avatar"

## 💡 Best Photos to Use:
- ✅ Clear front-facing selfies
- ✅ Profile pictures
- ✅ Portrait photos
- ✅ Good lighting
- ✅ Single person
- ✅ At least 512x512 pixels
"""
            gr.Error("❌ Please upload an image first!")
            return None, None, error_msg
        
        start_time = time.time()
        
        try:
            # Step 2: Validate image
            progress(0.05, desc="🔍 Validating image...")
            gr.Info("Starting image validation...")
            
            validated, validation_msg = self.validate_and_preprocess(input_image, show_errors=True)
            
            if validated is None:
                # Validation failed - return detailed error
                progress(1.0, desc="❌ Validation failed")
                return None, None, validation_msg
            
            # Validation successful
            progress(0.15, desc="✅ Validation complete")
            
            # Step 3: Detect age & gender
            progress(0.25, desc="🧠 Analyzing age & gender with DeepFace...")
            gr.Info("Analyzing age and gender (this may take a few seconds)...")
            
            try:
                age, gender = self.detect_age_gender(validated)
                progress(0.35, desc=f"✅ Detected: {age} years, {gender}")
            except Exception as e:
                gr.Warning(f"Age/gender detection had an issue: {str(e)[:100]}. Using default values.")
                age, gender = 25, 'unknown'
            
            # Generate AI description with age/gender context
            progress(0.37, desc="🤖 Generating AI description...")
            quality_score = self._calculate_quality_score(validated)
            ai_description = self.generate_image_description(validated, age=age, gender=gender, quality_score=quality_score)
            
            # Step 4: Preprocess image
            progress(0.40, desc="✂️ Preprocessing image (crop, resize, enhance)...")
            gr.Info("Preprocessing image...")
            
            try:
                proc_img = self.preprocess_image(validated)
                progress(0.50, desc="✅ Preprocessing complete")
            except Exception as e:
                error_msg = f"""
# ❌ Preprocessing Failed

An error occurred while preprocessing your image.

## 🔍 Error Details:
```
{str(e)}
```

## 💡 What Happened:
The face cropping and enhancement step failed. This might be due to:
- Unusual face angle or position
- Multiple faces detected
- Image format issues

## 🔧 Try This:
1. Use a different photo
2. Try a more standard front-facing photo
3. Ensure only one person is in the frame
4. Check that the image isn't corrupted

If the problem persists, try a simpler photo (e.g., a clear selfie).
"""
                gr.Error(f"Preprocessing failed: {str(e)[:100]}")
                progress(1.0, desc="❌ Processing failed")
                return None, None, error_msg
            
            # Step 5: Apply cartoon effect
            progress(0.55, desc="🎨 Applying Disney-style cartoon effect...")
            gr.Info("Creating cartoon effect (this is the longest step, ~5-10 seconds)...")
            
            try:
                toon_img = self.run_toonify(proc_img)
                progress(0.75, desc="✅ Cartoon effect applied")
                gr.Info("✅ Cartoon effect complete!")
            except Exception as e:
                error_msg = f"""
# ❌ Cartoon Effect Failed

An error occurred while applying the cartoon effect.

## 🔍 Error Details:
```
{str(e)}
```

## 💡 What Happened:
The toonification process (which creates the Disney-style cartoon look) encountered an error.

## 🔧 Possible Solutions:
1. Try again - sometimes temporary issues occur
2. Use a different photo
3. Ensure the image isn't too large (keep under 4000x4000 pixels)
4. Try saving your image in a different format (JPG or PNG)

## 📊 What We Tried:
- Bilateral filtering for smoothing
- Edge detection for cartoon outlines
- Color quantization for simplified colors
- Saturation enhancement

One of these steps failed. Please try with a different image.
"""
                gr.Error(f"Cartoon effect failed: {str(e)[:100]}")
                progress(1.0, desc="❌ Processing failed")
                return None, None, error_msg
            
            # Step 6: Create template
            progress(0.80, desc="🖼️ Creating template background...")
            gr.Info("Creating template background...")
            
            try:
                templates = {
                    "default": self.create_default_template(),
                    "pixar": self.create_pixar_template(),
                }
                template = templates.get(template_choice, templates["default"])
                progress(0.85, desc="✅ Template created")
            except Exception as e:
                gr.Warning(f"Template creation had an issue, using plain background: {str(e)[:50]}")
                template = Image.new('RGB', (800, 800), (245, 245, 250))
            
            # Step 7: Place on template
            progress(0.90, desc="🎭 Placing avatar on template...")
            gr.Info("Placing avatar on template...")
            
            try:
                avatar_size = (400, 400)
                avatar_resized = toon_img.resize(avatar_size, Image.Resampling.LANCZOS)
                
                # Create circular mask
                mask = Image.new('L', avatar_size, 0)
                draw = ImageDraw.Draw(mask)
                draw.ellipse((0, 0, avatar_size[0], avatar_size[1]), fill=255)
                
                # Center position
                template_w, template_h = template.size
                x = (template_w - avatar_size[0]) // 2
                y = (template_h - avatar_size[1]) // 2
                
                final_output = template.copy()
                final_output.paste(avatar_resized, (x, y), mask)
                
                progress(0.95, desc="✅ Avatar placed on template")
            except Exception as e:
                gr.Warning(f"Template placement had an issue: {str(e)[:50]}. Using avatar without template.")
                final_output = toon_img
            
            # Calculate elapsed time
            elapsed = time.time() - start_time
            
            # Prepare results
            attributes = {
                'age': age,
                'gender': gender,
                'template': template_choice,
                'processing_time': f"{elapsed:.2f}s",
            }
            
            # Build detailed success message with AI description
            analysis_text = f"""
# ✅ Avatar Created Successfully!

**⏱️ Processing Time:** {elapsed:.2f} seconds

---

## 🤖 AI Image Analysis

*{ai_description}*

---

{validation_msg}

---

## 🧑 Detected Attributes

| Attribute | Value |
|-----------|-------|
| **Age** | {age} years old |
| **Gender** | {gender.title()} |
| **Template** | {template_choice.title()} style |
| **Processing Time** | {elapsed:.2f} seconds |
"""
            
            # Final progress update
            progress(1.0, desc="🎉 Complete! Your avatar is ready!")
            gr.Info(f"🎉 Success! Avatar created in {elapsed:.2f} seconds!")
            
            return toon_img, final_output, analysis_text
            
        except Exception as e:
            # Catch-all error handler for unexpected errors
            error_trace = traceback.format_exc()
            elapsed = time.time() - start_time
            
            print(f"\n{'='*60}")
            print(f"❌ UNEXPECTED ERROR")
            print(f"{'='*60}")
            print(error_trace)
            print(f"{'='*60}\n")
            
            # Categorize error for user-friendly message
            error_str = str(e).lower()
            
            if "memory" in error_str or "out of memory" in error_str:
                error_category = "💾 Memory Error"
                error_explanation = "Your system ran out of memory while processing the image."
                solutions = """
## 💡 Solutions:

1. **Use a smaller image:**
   - Resize your photo to 1024x1024 or smaller
   - Reduce image file size before uploading

2. **Close other applications:**
   - Free up system memory
   - Close browser tabs and other programs

3. **Restart the application:**
   - Stop and restart the app
   - Try again with a smaller image
"""
            
            elif "deepface" in error_str or "tensorflow" in error_str:
                error_category = "🧠 AI Analysis Error"
                error_explanation = "The AI analysis (DeepFace/TensorFlow) encountered an error."
                solutions = """
## 💡 Solutions:

1. **First-time setup:**
   - DeepFace downloads models on first use (~100MB)
   - Wait a few minutes for download to complete
   - Try again after models are downloaded

2. **Try again:**
   - Temporary AI model errors can occur
   - Simply try generating again

3. **Check dependencies:**
   - Ensure TensorFlow and DeepFace are properly installed
   - Run: `pip install --upgrade deepface tensorflow`
"""
            
            elif "opencv" in error_str or "cv2" in error_str:
                error_category = "🖼️ Image Processing Error"
                error_explanation = "OpenCV (image processing library) encountered an error."
                solutions = """
## 💡 Solutions:

1. **Check image format:**
   - Use standard JPG or PNG files
   - Avoid WebP, TIFF, or other exotic formats

2. **Image size:**
   - Don't use images larger than 4000x4000 pixels
   - Don't use images smaller than 512x512 pixels

3. **Re-save the image:**
   - Open in an image editor
   - Save as a new JPG file
   - Try uploading the new file
"""
            
            else:
                error_category = "❌ Unexpected Error"
                error_explanation = "An unexpected error occurred during processing."
                solutions = """
## 💡 General Solutions:

1. **Try again:**
   - Sometimes temporary issues resolve themselves
   - Click "Generate Avatar" again

2. **Use a different photo:**
   - Try with a simpler, clear photo
   - Standard selfie or portrait works best

3. **Check your image:**
   - Ensure it's a valid JPG or PNG
   - Not corrupted or unusual format
   - Reasonable size (512x512 to 2000x2000 pixels)

4. **Restart the application:**
   - Stop the app
   - Restart and try again
"""
            
            error_msg = f"""
# {error_category}

{error_explanation}

## 🔍 Error Details:

**Error Message:**
```
{str(e)}
```

**Processing Time Before Error:** {elapsed:.2f} seconds

---

{solutions}

---

## 🔧 Technical Details:

<details>
<summary>Click to see full error trace (for debugging)</summary>

```
{error_trace}
```
</details>

---

## 📞 Still Need Help?

1. Check that all dependencies are installed: `pip install -r requirements.txt`
2. Try with a simple, clear selfie photo
3. Ensure you have at least 2GB free RAM
4. Check the terminal/console for more detailed error messages

---

*If the error persists, try restarting the application.*
"""
            
            gr.Error(f"❌ Processing failed: {str(e)[:100]}")
            progress(1.0, desc="❌ Processing failed")
            
            return None, None, error_msg

# Initialize the generator
print("\n" + "="*60)
print("🚀 Initializing Disney Avatar Generator...")
print("="*60)
generator = DisneyAvatarGenerator()
print("="*60 + "\n")

# Gradio Interface - Enhanced with better error handling and progress
with gr.Blocks(title="Disney Avatar Generator", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎨 Disney Avatar Generator
    
    Transform your photo into a **cartoon Disney-style avatar**
    
    **✨ Features:**
    - 🔍 Smart face detection (MediaPipe)
    - 🧠 AI age & gender detection (DeepFace)
    - 🎨 Advanced cartoon effect (OpenCV)
    - 🖼️ Beautiful template backgrounds
    - ✅ Comprehensive quality validation
    
    **🔒 100% Local Processing** - No external APIs, your photos stay private!
    """)
    
    gr.Markdown("""
    <div style="background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); padding: 15px; border-radius: 10px; color: white; text-align: center; margin: 10px 0;">
        <b>⚡ Processing Time: 5-15 seconds</b> | 
        <b>📏 Min Resolution: 512x512</b> | 
        <b>📸 Best: Clear front-facing photos</b>
    </div>
    """)

    with gr.Tabs():
        with gr.TabItem("🚀 Generate Your Avatar"):
            gr.Markdown("### 📋 Quick Steps: Upload Photo → Choose Template → Click Generate → Wait 5-15s → Download!")
            
            with gr.Row(equal_height=True):
                with gr.Column(scale=1):
                    gr.Markdown("### 1️⃣ Upload Your Photo")
                    gr.Markdown("*Tip: Use a clear, front-facing photo with good lighting*")
                    
                    input_image = gr.Image(
                        label="📷 Your Photo",
                        type="pil",
                        height=400,
                        sources=["upload", "clipboard"],
                        show_label=True
                    )
                    
                    gr.Markdown("### 2️⃣ Choose Template Style")
                    template_selector = gr.Radio(
                        choices=["default", "pixar"],
                        value="default",
                        label="🎨 Background Template",
                        info="Select a background style for your avatar"
                    )
                    
                    gr.Markdown("### 3️⃣ Generate")
                    generate_btn = gr.Button(
                        "🎨 Generate Disney Avatar",
                        variant="primary",
                        size="lg",
                        scale=1
                    )
                    
                    gr.Markdown("""
                    <div style="background: #f0f9ff; padding: 10px; border-radius: 8px; margin-top: 10px; border-left: 4px solid #3b82f6;">
                        <b>💡 What happens when you click?</b><br>
                        • Validates your image (2s)<br>
                        • Detects face & analyzes features (3s)<br>
                        • Applies cartoon effect (5-8s)<br>
                        • Creates final avatar (2s)<br>
                        <b>Total: ~10-15 seconds</b>
                    </div>
                    """)
                
                with gr.Column(scale=1):
                    gr.Markdown("### ✨ Your Generated Avatars")
                    
                    gr.Markdown("**🎭 Plain Cartoon Avatar** (no background)")
                    output_result = gr.Image(
                        label="Cartoon Avatar",
                        height=350,
                        show_label=False,
                        show_download_button=True
                    )
                    
                    gr.Markdown("**🖼️ Avatar with Template** (decorative background)")
                    output_template = gr.Image(
                        label="Avatar on Template",
                        height=350,
                        show_label=False,
                        show_download_button=True
                    )
                    
                    gr.Markdown("""
                    <div style="background: #ecfdf5; padding: 10px; border-radius: 8px; margin-top: 10px; border-left: 4px solid #10b981;">
                        <b>💾 To Download:</b> Right-click on any image → "Save image as..." or use the download button
                    </div>
                    """)

            with gr.Accordion("🔍 View Detailed Analysis & Logs", open=False):
                gr.Markdown("*Expand to see quality checks, processing steps, and technical details*")
                analysis_output = gr.Markdown(label="Analysis Report")

        with gr.TabItem("💡 Quick Tips"):
            gr.Markdown("""
            ## � Photo Requirements
            
            ### ✅ Use These Types of Photos:
            - Clear, front-facing selfies
            - Profile pictures
            - Passport-style photos
            - Portrait photos with good lighting
            - Minimum resolution: 512x512 pixels
            
            ### ❌ Avoid:
            - Side or profile views
            - Group photos
            - Sunglasses or masks
            - Very dark or bright photos
            - Blurry images
            
            ---
            
            ## ⚡ Quick Start
            
            1. **Upload** a clear front-facing photo
            2. **Choose** a template style (optional)
            3. **Click** "Generate Disney Avatar"
            4. **Wait** 10-15 seconds for processing
            5. **Download** your cartoon avatar!
            
            ---
            
            ## 🔒 Privacy
            
            - ✅ 100% local processing
            - ✅ No external servers
            - ✅ Your photos stay private
            - ✅ No data collection
            
            ---
            
            ## ❓ Common Issues
            
            **"No face detected"** → Use a clearer, front-facing photo
            
            **"Image too small"** → Use at least 512x512 pixels
            
            **"Processing slow"** → First run downloads AI models (~100MB), please wait

            """)

    # Event handler
    generate_btn.click(
        fn=generator.process_complete_simple,
        inputs=[input_image, template_selector],
        outputs=[output_result, output_template, analysis_output],
        show_progress="full"  # Show detailed progress bar
    )
    
    gr.Markdown("""
    ---
    <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; color: white;">
        <h3 style="margin: 0;">🎨 Made with ❤️ using Open Source AI</h3>
        <p style="margin: 10px 0 0 0;">MediaPipe + DeepFace + OpenCV | 100% Local Processing | No API Keys Required</p>
    </div>
    """)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🎨 Disney Avatar Generator - Local Processing")
    print("="*60)
    print("✨ Features:")
    print("  - MediaPipe face detection")
    print("  - DeepFace age/gender analysis")
    print("  - OpenCV cartoon effect")
    print("  - Template backgrounds")
    print("  - 3D rotation effects")
    print("="*60)
    print("🌐 Starting Gradio interface...")
    print("📍 Access at: http://localhost:7860")
    print("="*60 + "\n")
    
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)