from fastapi import APIRouter, UploadFile, File

from app.services.video_service import VideoService
from app.models.video_model import UploadResponse

router = APIRouter()


@router.post("/upload-video", response_model=UploadResponse)
async def upload_video(file: UploadFile = File(...)):

    saved = await VideoService.save_video(file)

    return UploadResponse(
        success=True,
        filename=saved.name,
        message="Video uploaded successfully"
    )