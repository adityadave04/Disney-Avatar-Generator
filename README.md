# 🎨 Disney Avatar Generator

Transform your photos into Disney-style cartoon avatars using AI and computer vision!

## ✨ Features

- 🔍 **MediaPipe Face Detection** - Accurate face detection and alignment
- 🧠 **DeepFace Analysis** - Age and gender detection
- 🎨 **OpenCV Toonification** - Convert photos to cartoon style
- 🤖 **Gemini AI Descriptions** - AI-powered image analysis and descriptions
- 🖼️ **Template Backgrounds** - Beautiful gradient backgrounds
- 🔄 **3D Rotation Effects** - Optional rotation for dynamic look
- 🚀 **Fast Processing** - 10-15 seconds per image
- 🔒 **Privacy-Focused** - Face processing done locally, only image descriptions use Gemini API

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Setup Gemini API (Optional but Recommended)

The app uses Google's Gemini AI for generating image descriptions. You can use the app without it, but descriptions will be skipped.

1. **Get a free API key** from [Google AI Studio](https://aistudio.google.com/app/apikey)
2. **Create a `.env` file** in the project root:
   ```bash
   GEMINI_API_KEY=your_api_key_here
   ```
3. That's it! The app will automatically use it.

> **Note:** Without the API key, the app will still work - face detection, cartoon effects, and avatar generation will function normally. Only the AI image descriptions will be skipped.

### 3. Run the Web Interface

```bash
python app.py
```

Then open your browser to: http://localhost:7860

### 3. Or Use the Command Line

```python
from app import DisneyAvatarGenerator

generator = DisneyAvatarGenerator()

# Process an image
result, analysis = generator.main_pipeline(
    input_path="your_photo.jpg",
    template_path="template.png",
    intermediate_avatar="avatar.png",
    template_output="final_output.png",
    output_rotated="final_output_rotated.png"
)
```

Or use the example script:

```bash
python example_pipeline.py your_photo.jpg
```

## 📋 Pipeline Steps

The avatar generation follows these steps:

### Step 1: Input Validation
- Accept/upload user photo
- Validate image contains a face (MediaPipe)
- Check image quality (resolution, sharpness, blur, lighting)
- Check face alignment and centering

### Step 2: Preprocessing
- Crop and align the face
- Resize to standard size (1024×1024)
- Enhance sharpness and contrast

### Step 3: Age & Gender Detection
- Use DeepFace to estimate age and gender
- Store results for analysis

### Step 4: Toonification (Cartoon Effect)
- Apply bilateral filtering for smooth colors
- Detect edges using adaptive thresholding
- Quantize colors for cartoon look (k-means clustering)
- Enhance saturation for vibrant Disney-style colors
- Combine edges with quantized colors

### Step 5: Template Placement
- Load or create template background
- Resize avatar to fit
- Create circular mask
- Composite avatar onto template

### Step 6: 3D Effect (Optional)
- Apply rotation transformation
- Create subtle 3D appearance

## 🔧 Technologies Used

- **MediaPipe** - Google's ML face detection (99%+ accuracy)
- **DeepFace** - Age and gender analysis
- **OpenCV** - Image processing and cartoon effects
- **Gemini AI** - AI-powered image descriptions (optional)
- **Gradio** - Web interface
- **PIL (Pillow)** - Image manipulation
- **NumPy** - Numerical operations

## 💡 Tips for Best Results

- ✅ Use clear, front-facing photos
- ✅ Ensure good lighting (not too dark/bright)
- ✅ Minimum 512x512 pixels resolution
- ✅ Sharp focus (not blurry)
- ✅ Single person in frame
- ✅ Center your face in the frame
- ✅ Face should occupy 10-50% of the image

## 📊 Quality Checks

Your image is automatically checked for:

| Metric | Weight | Good Score |
|--------|--------|------------|
| Resolution | 20pts | 512x512+ pixels |
| Face Detection | 25pts | Single face detected |
| Sharpness | 20pts | Clear, not blurry |
| Lighting | 15pts | Brightness 70-180 |
| Alignment | 10pts | Face centered |
| Face Size | 10pts | 10-50% of image |

**Quality Score Interpretation:**
- 90-100: Excellent ✨
- 75-89: Good ✅
- 60-74: Acceptable ⚠️
- Below 60: Needs improvement ❌

## 🎨 How It Works

### Toonification Process

1. **Bilateral Filtering** - Smooths colors while preserving edges
2. **Edge Detection** - Finds face/feature boundaries using adaptive thresholding
3. **Color Quantization** - Reduces colors to 8-16 main colors using k-means
4. **Saturation Boost** - Enhances color vibrancy by 30%
5. **Edge Overlay** - Combines edges with quantized colors for cartoon look

### Template System

The app includes several template styles:
- **Default** - Clean neutral gradient
- **Pixar** - Sky blue Pixar-style background

You can also create custom templates or use your own images.

## 📁 Output Files

When processing an image, you'll get:

- `preprocessed.png` - Cropped and enhanced face
- `avatar.png` - Cartoon-style avatar
- `final_output.png` - Avatar on template background
- `final_output_rotated.png` - Final image with 3D rotation effect

## 🆚 Advantages vs API-based Solutions

| Feature | This App | API-based |
|---------|----------|-----------|
| Setup Time | 5 minutes | 15-30 minutes |
| API Keys | 1 optional (Gemini) | Multiple required |
| Cost | Free* | $0.01-0.50 per image |
| Processing Time | 10-15 seconds | 30-120 seconds |
| Privacy | Face processing local | Data sent to servers |
| Offline | Mostly offline** | Requires internet |
| Consistency | Always same | Varies by model |
| Customization | Full control | Limited |

*Gemini API is free for personal use  
**Works offline except for Gemini image descriptions (optional feature)

## 🐛 Troubleshooting

### No face detected
- Ensure face is clearly visible
- Check lighting is adequate
- Try a front-facing photo
- Remove sunglasses or face coverings

### Blurry results
- Use a higher resolution image (min 512x512)
- Ensure original photo is sharp
- Try better lighting conditions

### DeepFace errors
- First run downloads models (~100MB) - be patient
- Check internet connection for first run
- Models are cached for offline use after first download

### Installation issues
- Use Python 3.8-3.11 (TensorFlow compatibility)
- Install Visual C++ Redistributable (Windows)
- Use `pip install --upgrade pip` before installing requirements

## 📦 Requirements

- Python 3.8-3.11
- 2GB RAM minimum
- 500MB disk space (for ML models)
- Windows/Linux/macOS

## 🎯 Use Cases

- Create fun profile pictures
- Generate cartoon avatars for social media
- Transform family photos into Disney-style art
- Create unique character designs
- Educational projects
- Game character concepts

## 🔒 Privacy

Your privacy is protected:
- **Face detection & cartoon effects** - 100% local processing
- **AI descriptions** - Optional Gemini API feature (can be disabled by not setting API key)
- No tracking or analytics
- No image storage on servers
- Your photos stay on your computer

**Note:** If you use the Gemini API feature, only a description request is sent to Google's servers for generating image analysis text. The actual face processing and cartoon generation happens entirely on your computer.

## 📝 License

MIT License - Free to use and modify

## 🙏 Credits

Built with open source technologies:
- MediaPipe by Google
- DeepFace by Serengil
- OpenCV
- Gradio
- And many other amazing open source projects

---

**Made with ❤️ - No external APIs required!**
