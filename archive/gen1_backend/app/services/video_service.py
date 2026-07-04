from pathlib import Path
import shutil
from fastapi import UploadFile

UPLOAD_FOLDER = Path("backend/uploads")
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)


class VideoService:

    @staticmethod
    async def save_video(file: UploadFile):

        destination = UPLOAD_FOLDER / file.filename

        with destination.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        return destination