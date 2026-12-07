from functools import lru_cache

from fastapi import APIRouter, File, Form, UploadFile


router = APIRouter(tags=["image retrieval"])


@lru_cache(maxsize=1)
def get_controller():
    from .IRESGController import IRESGController

    return IRESGController()


@router.get("/create_gallery")
def create_gallery():
    return get_controller().create_gallery()


@router.post("/retrieve")
def retrieve(
    file: UploadFile = File(...),
    triplets: str = Form(...),
    edit: int = Form(...),
):
    return get_controller().retrieve(file=file, triplet_str=triplets, edit=edit)


@router.get("/images/{filename}")
def serve_image(filename: str):
    return get_controller().serve_image(filename)
