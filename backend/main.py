
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import pandas as pd
from backend.services.llm import interpret_question
from pathlib import Path
import pandas as pd
import shutil

from backend.services.training import train_vae
from backend.services.generation import generate_synthetic_data

app = FastAPI(
    title="Synthetic Data Generator API",
    description="API per generazione di dati sintetici tramite VAE",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
def home():
    return {
        "message": "Synthetic Data Generator API attiva",
        "status": "online"
    }


@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Carica un file CSV."
        )

    file_path = UPLOAD_DIR / "uploaded_dataset.csv"

    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        df = pd.read_csv(file_path)

        return {
            "message": "Dataset caricato correttamente",
            "filename": file.filename,
            "rows": len(df),
            "columns": list(df.columns),
            "preview": df.head(5).to_dict(orient="records")
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/train")
def train_model():

    try:
        train_vae()

        return {
            "message": "Modello VAE addestrato correttamente",
            "status": "success"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate")
def generate_data(num_samples: int = 768):

    if num_samples < 1 or num_samples > 10000:
        raise HTTPException(
            status_code=400,
            detail="num_samples deve essere compreso tra 1 e 10000."
        )

    try:
        df = generate_synthetic_data(num_samples)

        return {
            "message": "Dati sintetici generati correttamente",
            "rows": len(df),
            "columns": list(df.columns),
            "preview": df.head(5).to_dict(orient="records"),
            "file": "data/synthetic/pima_synthetic.csv"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@app.get("/download")
def download_synthetic_data():

    file_path = Path("data/synthetic/pima_synthetic.csv")

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Nessun dataset sintetico disponibile. Genera prima i dati."
        )

    return FileResponse(
        path=file_path,
        filename="pima_synthetic.csv",
        media_type="text/csv"
    )


from pydantic import BaseModel


class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_data(request: QuestionRequest):
    file_path = Path("data/synthetic/pima_synthetic.csv")

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Genera prima il dataset sintetico."
        )

    try:
        df = pd.read_csv(file_path)

        interpretation = interpret_question(
            request.question,
            df.columns.tolist()
        )

        operation = interpretation.get("operation")
        column = interpretation.get("column")

        if operation == "describe":
            if column:
                if column not in df.columns:
                    raise HTTPException(status_code=400, detail="Colonna non valida.")
                result = df[column].describe().to_dict()
            else:
                result = df.describe().to_dict()

        elif operation == "mean":
            if column not in df.columns:
                raise HTTPException(status_code=400, detail="Colonna non valida.")
            result = {"mean": float(df[column].mean())}

        elif operation == "correlation":
            result = df.corr(numeric_only=True).round(3).to_dict()

        else:
            raise HTTPException(status_code=400, detail="Operazione non supportata.")

        return {
            "question": request.question,
            "operation": operation,
            "column": column,
            "result": result
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
