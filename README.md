# Room Wall Color Visualizer

This is local demo.

It changes wall color in room photo.

It does this:

1. You upload image
2. You click wall
3. App finds clicked wall area
4. You choose color
5. App paints only that area

It is proof of concept.

It is not final product.

## What Gets Installed

This project has three parts.

### Web App

FastAPI serves browser page.

Browser page is `static/index.html`.

API code is in `app/`.

### SAM2

SAM2 finds wall area from one click.

It is installed from GitHub.

Domain used: `github.com`

### Model File

Model file is learned data.

App needs it before wall detection works.

It is saved here:

```text
checkpoints/sam2_hiera_small.pt
```

Domain used: `dl.fbaipublicfiles.com`

## Requirements

Install these first.

- Python 3.10 or newer
- `pip`
- `git`
- `wget`

NVIDIA GPU is optional.

CPU works, but slow.

## Full Installation

Run all commands from project folder:

```text
baetes-poc
```

### 1. Create Python Environment

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell

py -m venv .venv

OR

python3 -m venv .venv

.\.venv\bin\Activate.ps1

OR for linux

source ./.venv/bin/activate
```

You should see `.venv` in terminal.

### 2. Upgrade Pip

```bash

python -m pip install --upgrade pip

OR

python3 -m pip install --upgrade pip

```

### 3. Install Project Packages

```bash
pip install -r requirements.txt
```

This installs:

- FastAPI server
- Image processing tools
- PyTorch
- Upload support

### 4. Download SAM2 Code

This uses internet.

Domain used: `github.com`

```bash
git clone https://github.com/facebookresearch/sam2.git
```

### 5. Install SAM2

```bash
cd sam2
pip install -e .
cd ..
```

### 6. Download Model File

This uses internet.

Domain used: `dl.fbaipublicfiles.com`

File size is about 183 MB.

```bash
mkdir -p checkpoints
wget -O checkpoints/sam2_hiera_small.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt
```

Optional larger models:

```bash
wget -O checkpoints/sam2_hiera_large.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
```

Use matching model config:

```text
small      checkpoints/sam2_hiera_small.pt       configs/sam2/sam2_hiera_s.yaml
large      checkpoints/sam2_hiera_large.pt       configs/sam2/sam2_hiera_l.yaml
```

### 7. Confirm Files

These should exist:

```text
app/main.py
static/index.html
requirements.txt
checkpoints/sam2_hiera_small.pt
sam2/
```

## Run App

Keep virtual environment active.

Start server:

```bash
uvicorn app.main:app --reload --port 8000
```


Available model sizes:

```text
small
large
```


Available quality modes:

```text
fast      768 px longest side
balanced 1024 px longest side
quality  1536 px longest side
max      2048 px longest side
```

Higher quality mode can improve edges.

It also uses more time.

It also uses more memory.

Available CUDA precision modes:

```text
auto
bf16
fp16
fp32
```

CUDA uses TF32 when available.

CPU ignores CUDA precision.

Open browser:

```text
http://localhost:8000
```

Leave terminal open.

Stop server with:

```text
Ctrl + C
```

## How To Use

1. Open `http://localhost:8000`
2. Click upload button
3. Choose JPG or PNG room photo
4. Click wall area in photo
5. Pick color
6. Click Apply Color
7. Wait until image updates

Click Reset to restore original image.

Click another wall point to replace selection.

## How It Works

Browser sends image, click point, and color.

Server receives request at:

```text
POST /recolor
```

Server resizes large image before detection.

SAM2 finds area around clicked point.

App creates mask from SAM2 result.

App changes hue and saturation inside mask.

App keeps brightness unchanged.

That keeps shadows and lighting visible.

Server sends recolored JPEG back.

Browser displays returned image.

## Speed

GPU machine:

```text
1 to 3 seconds
```

CPU machine:

```text
10 to 40 seconds
```

First request can be slower.

Model loads once at startup.

Second request should be faster.

## Good First Test

Use simple room image.

Best test image has:

- Bright lighting
- Plain wall
- Clear wall edges
- Furniture with different color

Avoid first test with:

- Dark room
- White cupboard beside white wall
- Mirror
- Glass
- Heavy wallpaper pattern

## Common Errors

### `ModuleNotFoundError`

Package is missing.

Run:

```bash
pip install -r requirements.txt
```

If error says `sam2`, install SAM2 again:

```bash
cd sam2
pip install -e .
cd ..
```

### `SAM2 checkpoint not found`

Model file is missing.

Download it again:

```bash
mkdir -p checkpoints
wget -O checkpoints/sam2_hiera_small.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt
```

### Browser Shows Server Error

Check terminal logs.

Most common causes:

- SAM2 not installed
- Model file missing
- Image too large
- Unsupported image type

### App Is Very Slow

This is normal on CPU.

Try smaller image.

Use image under 2000 pixels wide.

## Project Files

```text
app/main.py
```

FastAPI app and `/recolor` endpoint.

```text
app/segmentation.py
```

SAM2 loading, wall mask, recolor logic.

```text
app/utils.py
```

Image decode, JPEG encode, color parsing.

```text
static/index.html
```

Upload page and browser behavior.

```text
checkpoints/
```

Model file folder.

## Known Limits

White cupboards may be recolored.

Dark rooms may show weak color.

Patterned walls may look flat.

Glass may segment badly.

Only one surface at time.

No save button yet.

## Technical Process

FastAPI starts first.

During startup, app loads SAM2 once.

SAM2 checkpoint path defaults to:

```text
checkpoints/sam2_hiera_small.pt
```

SAM2 model config defaults to:

```text
configs/sam2/sam2_hiera_s.yaml
```

These can be changed with environment variables:

```text
SAM2_MODEL_SIZE: "small" | "large"
SAM2_QUALITY_MODE: "fast" | "balanced" | "quality" | "max"
SAM2_CUDA_PRECISION: "auto" | "bf16" | "fp16" | "fp32"
```

Browser sends `POST /recolor`.

Request contains:

- Uploaded image
- Click `x` coordinate
- Click `y` coordinate
- Target hex color

Server validates uploaded file.

Only JPEG and PNG work.

Maximum image size is 10 MB.

Pillow verifies image bytes.

OpenCV converts image from RGB to BGR.

OpenCV uses BGR internally.

SAM2 needs RGB input.

Before segmentation, OpenCV converts BGR to RGB.

Large images are resized before inference.

Default longest side is 1024 pixels.

Click coordinates are scaled with image.

This keeps SAM2 faster.

SAM2 receives one positive point prompt.

That point is user wall click.

SAM2 returns multiple possible masks.

Project picks highest score mask.

Mask is converted to 8-bit image.

White pixels mean selected wall.

Black pixels mean untouched area.

Recoloring happens in HSV color space.

OpenCV converts BGR image to HSV.

Target hex color becomes target HSV.

Inside mask only:

- Hue changes to target hue
- Saturation changes to target saturation
- Value stays unchanged

Keeping value preserves light.

Shadows remain visible.

Wall texture remains more natural.

After recolor, OpenCV converts HSV back to BGR.

If image was resized, result scales back.

Server encodes final BGR image as JPEG.

Browser receives JPEG response.

Browser replaces preview image.
# sam2-opencv
