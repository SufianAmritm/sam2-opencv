import logging

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from app.segmentation import load_segmenter, recolor_at_point
from app.utils import decode_image, encode_jpeg

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Room Wall Color Visualizer POC")


@app.on_event("startup")
async def startup() -> None:
    """Load SAM2 model on application startup."""
    load_segmenter()


@app.post("/recolor")
async def recolor(
    image: UploadFile = File(...),
    x: float = Form(...),
    y: float = Form(...),
    color: str = Form(...),
) -> Response:
    """Recolor clicked surface in uploaded image."""
    try:
        image_bgr = decode_image(await image.read(), image.content_type)
        result = recolor_at_point(image_bgr, x, y, color)
        return Response(content=encode_jpeg(result), media_type="image/jpeg")
    except ValueError as exc:
        message = str(exc)
        status_code = 422 if "Coordinates" in message else 400
        raise HTTPException(status_code=status_code, detail=message) from exc
    except RuntimeError as exc:
        logger.exception("Recolor failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


app.mount("/", StaticFiles(directory="static", html=True), name="static")
