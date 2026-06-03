"""
app_api.py — Serveur FastAPI pour la classification de tumeurs cérébrales par IRM
==================================================================================
Phase : Développement (Mock Mode — modèle non encore entraîné)
Auteur : Généré automatiquement
Classes : glioma (0) | meningioma (1) | notumor (2) | pituitary (3)

Pipeline de prétraitement respecté à la lettre :
  1. Conversion en RGB (suppression canal alpha RGBA)
  2. Resize avec letterboxing (aspect ratio préservé, padding noir) → 256×256
  3. CenterCrop → 224×224
  4. Normalisation [0,255] → [0.0, 1.0]
  5. Normalisation ImageNet par canal (mean / std)

Usage :
    uvicorn app_api:app --host 0.0.0.0 --port 8000 --reload
"""

import io
import time
import random
import logging
from typing import Dict, List

import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration du logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("brain_tumor_api")

# ---------------------------------------------------------------------------
# Constantes métier
# ---------------------------------------------------------------------------

# Ordre ALPHABÉTIQUE strict — ne pas modifier sans aligner le modèle
CLASS_NAMES: List[str] = ["glioma", "meningioma", "notumor", "pituitary"]

# Dimensions attendues par le pipeline
RESIZE_DIM: int = 256          # cible du redimensionnement avec letterboxing
CROP_DIM: int = 224            # taille finale après CenterCrop
IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]   # mean R, G, B
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]    # std  R, G, B

# ---------------------------------------------------------------------------
# Schémas Pydantic (réponses API)
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    message: str
    version: str
    mode: str


class PredictionResponse(BaseModel):
    predicted_class: str
    predicted_index: int
    probabilities: Dict[str, float]
    inference_time_ms: float
    mode: str
    preprocessing_shape: List[int]   # shape du tensor après prétraitement


# ---------------------------------------------------------------------------
# Application FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Brain Tumor Classifier API",
    description=(
        "API de classification de tumeurs cérébrales par IRM. "
        "Actuellement en Mock Mode — le vrai modèle sera branché via le TODO ci-dessous."
    ),
    version="1.0.0",
)

# Autorisation CORS pour que Streamlit (port 8501) puisse appeler l'API (port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # restreindre en production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Fonctions de prétraitement
# ---------------------------------------------------------------------------

def convert_to_rgb(image: Image.Image) -> Image.Image:
    """
    Étape 1 — Conversion en RGB.
    Supprime le canal alpha si l'image est en mode RGBA ou PA,
    puis force le mode RGB (gère aussi L, CMYK, etc.).
    """
    if image.mode in ("RGBA", "PA"):
        # Composite sur fond noir pour préserver l'information visuelle
        background = Image.new("RGB", image.size, (0, 0, 0))
        if image.mode == "PA":
            image = image.convert("RGBA")
        background.paste(image, mask=image.split()[3])  # canal alpha comme masque
        return background
    return image.convert("RGB")


def letterbox_resize(image: Image.Image, target: int = RESIZE_DIM) -> Image.Image:
    """
    Étape 2 — Redimensionnement avec préservation du ratio + padding noir.
    L'image est mise à l'échelle pour tenir dans un carré target×target
    sans déformation, puis centrée sur un fond noir.
    """
    original_w, original_h = image.size
    scale = target / max(original_w, original_h)
    new_w = int(original_w * scale)
    new_h = int(original_h * scale)

    resized = image.resize((new_w, new_h), Image.LANCZOS)

    # Canvas noir target×target
    canvas = Image.new("RGB", (target, target), (0, 0, 0))
    offset_x = (target - new_w) // 2
    offset_y = (target - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))

    return canvas


def center_crop(image: Image.Image, crop_size: int = CROP_DIM) -> Image.Image:
    """
    Étape 3 — CenterCrop : découpe un carré crop_size×crop_size au centre.
    """
    w, h = image.size
    left   = (w - crop_size) // 2
    top    = (h - crop_size) // 2
    right  = left + crop_size
    bottom = top  + crop_size
    return image.crop((left, top, right, bottom))


def normalize_pixels(array: np.ndarray) -> np.ndarray:
    """
    Étape 4 — Normalisation [0, 255] → [0.0, 1.0].
    """
    return array.astype(np.float32) / 255.0


def apply_imagenet_normalization(array: np.ndarray) -> np.ndarray:
    """
    Étape 5 — Soustraction de la mean ImageNet et division par la std, par canal.
    Entrée attendue : array de shape (H, W, 3) avec valeurs dans [0.0, 1.0].
    """
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)   # shape (3,)
    std  = np.array(IMAGENET_STD,  dtype=np.float32)   # shape (3,)
    return (array - mean) / std


def preprocess_image(raw_bytes: bytes) -> np.ndarray:
    """
    Pipeline complet de prétraitement d'une image IRM brute.

    Retourne un numpy array de shape (1, 224, 224, 3) prêt à être consommé
    par le modèle (format channels-last).

    Pour un modèle PyTorch attendant (1, 3, 224, 224), transposer avec :
        tensor = np.transpose(array[0], (2, 0, 1))[np.newaxis, ...]
    ou via torchvision.transforms.ToTensor().
    """
    # Chargement depuis les bytes bruts
    image = Image.open(io.BytesIO(raw_bytes))
    logger.debug(f"Image originale — mode={image.mode}, size={image.size}")

    # 1. Conversion RGB
    image = convert_to_rgb(image)

    # 2. Letterbox resize 256×256
    image = letterbox_resize(image, target=RESIZE_DIM)

    # 3. CenterCrop 224×224
    image = center_crop(image, crop_size=CROP_DIM)

    # Conversion PIL → numpy
    array = np.array(image)  # shape: (224, 224, 3), dtype: uint8

    # 4. Normalisation [0,255] → [0.0, 1.0]
    array = normalize_pixels(array)

    # 5. Normalisation ImageNet
    array = apply_imagenet_normalization(array)

    # Ajout de la dimension batch → (1, 224, 224, 3)
    array = np.expand_dims(array, axis=0)

    logger.info(f"Prétraitement terminé — shape={array.shape}, dtype={array.dtype}")
    return array


# ---------------------------------------------------------------------------
# Simulation de prédiction (Mock)
# ---------------------------------------------------------------------------

def mock_predict(preprocessed: np.ndarray) -> Dict:
    """
    Simulation d'une inférence en attendant le vrai modèle.
    Génère des probabilités aléatoires softmax-like cohérentes.

    # TODO: Insérer le modèle entraîné ici
    # ---------------------------------------------------------------
    # Remplacer TOUT ce bloc par l'appel réel au modèle, par exemple :
    #
    # import torch, torchvision
    # model = torch.load("models/brain_tumor_model.pth")
    # model.eval()
    #
    # # Conversion numpy → tensor PyTorch (channels-first)
    # tensor = torch.tensor(preprocessed).permute(0, 3, 1, 2)  # (1,3,224,224)
    #
    # with torch.no_grad():
    #     logits = model(tensor)                   # shape: (1, 4)
    #     probabilities = torch.softmax(logits, dim=1).squeeze().numpy()
    #
    # predicted_index = int(np.argmax(probabilities))
    # ---------------------------------------------------------------
    """
    # --- MOCK : logits aléatoires → softmax ---
    raw_scores = np.random.randn(len(CLASS_NAMES)).astype(np.float32)
    exp_scores = np.exp(raw_scores - np.max(raw_scores))   # stable softmax
    probabilities = exp_scores / exp_scores.sum()

    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_index]

    return {
        "predicted_index": predicted_index,
        "predicted_class": predicted_class,
        "probabilities": {
            cls: float(round(prob, 6))
            for cls, prob in zip(CLASS_NAMES, probabilities)
        },
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health_check():
    """
    Vérifie que le serveur est opérationnel.
    Utilisé par Streamlit pour s'assurer que l'API est joignable avant d'envoyer une image.
    """
    return HealthResponse(
        status="ok",
        message="Brain Tumor Classifier API is running.",
        version="1.0.0",
        mode="mock",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(file: UploadFile = File(...)):
    """
    Endpoint principal de classification IRM.

    - Reçoit une image (JPG / JPEG / PNG) via multipart/form-data.
    - Applique le pipeline de prétraitement complet.
    - Simule une prédiction (Mock) — à remplacer par le vrai modèle.
    - Retourne la classe prédite, les probabilités et le temps d'inférence.
    """
    # --- Validation du type MIME ---
    allowed_types = {"image/jpeg", "image/jpg", "image/png"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Type de fichier non supporté : {file.content_type}. "
                   f"Formats acceptés : JPG, JPEG, PNG.",
        )

    # --- Lecture des bytes ---
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Le fichier reçu est vide.")

    logger.info(f"Image reçue — nom={file.filename}, taille={len(raw_bytes)} bytes")

    # --- Prétraitement ---
    try:
        preprocessed = preprocess_image(raw_bytes)
    except Exception as exc:
        logger.error(f"Erreur de prétraitement : {exc}", exc_info=True)
        raise HTTPException(
            status_code=422,
            detail=f"Impossible de prétraiter l'image : {str(exc)}",
        )

    # --- Inférence (Mock) ---
    t0 = time.perf_counter()
    prediction = mock_predict(preprocessed)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    # Temps fictif plus réaliste (simule GPU inference ~10–80 ms)
    simulated_ms = round(random.uniform(10.0, 80.0), 2)

    logger.info(
        f"Prédiction — classe={prediction['predicted_class']}, "
        f"index={prediction['predicted_index']}, "
        f"temps simulé={simulated_ms} ms"
    )

    return PredictionResponse(
        predicted_class=prediction["predicted_class"],
        predicted_index=prediction["predicted_index"],
        probabilities=prediction["probabilities"],
        inference_time_ms=simulated_ms,
        mode="mock",
        preprocessing_shape=list(preprocessed.shape),  # [1, 224, 224, 3]
    )
