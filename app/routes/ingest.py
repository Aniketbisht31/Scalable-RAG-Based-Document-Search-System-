from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException
from app.models.schemas import IngestResponse
from ingestion.pipeline import IngestionPipeline
import os
import shutil

router = APIRouter()
pipeline = IngestionPipeline()
UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

async def process_upload_background(file_path: str, filename: str):
    try:
        await pipeline.process_file(file_path, {"filename": filename})
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename.endswith(('.txt', '.pdf')):
        raise HTTPException(status_code=400, detail="Only .txt and .pdf files are supported")
        
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    background_tasks.add_task(process_upload_background, file_path, file.filename)
    
    return IngestResponse(
        status="processing",
        message=f"Document {file.filename} queued for ingestion.",
        total_chunks=0
    )
