"""E-commerce content prediction, customer segmentation and review search API."""

import os
import json
import pickle
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import requests
import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints
from catboost import CatBoostClassifier, Pool
from ml_tools.recsys.utils import build_content_features
from ml_tools.utils import AuthConfig, search

logger = logging.getLogger(__name__)

MODEL_PATH = Path(os.getenv(
    "MODEL_PATH", str(Path(os.getenv("DATA_DIR", "/srv/data")) / "models" / "ecom_classifier.cb"),
))
MODEL_SCHEMA_PATH = Path(os.getenv("MODEL_SCHEMA_PATH", str(MODEL_PATH.with_suffix(".schema.json"))))
SEGMENTATION_MODEL_PATH = (
    Path(os.getenv("DATA_DIR", "/srv/data")) / "pipelines-data" / "segmentation_model.pkl"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.classifier_model = None
    if SEGMENTATION_MODEL_PATH.is_file():
        try:
            with SEGMENTATION_MODEL_PATH.open("rb") as model_file:
                app.state.classifier_model = pickle.load(model_file)
        except Exception:
            logger.warning("Segmentation model could not be loaded; /classifier/ is unavailable")
    config_path = Path(os.getenv("CONFIG_DIR", "configs")) / "index_config.yml"
    config = yaml.safe_load(config_path.read_text()) if config_path.is_file() else {}
    app.state.search_index = os.getenv("SEARCH_INDEX") or config.get("elastic_index_settings", {}).get("name", "index12")
    app.state.search_auth = AuthConfig(
        ZINCSEARCH_URL=os.getenv("ZINCSEARCH_URL", "http://localhost:4080"),
        USERNAME=os.getenv("ZINCSEARCH_USERNAME"),
        PASSWORD=os.getenv("ZINCSEARCH_PASSWORD"),
    )
    app.state.model = None
    app.state.model_schema = None
    try:
        model = CatBoostClassifier()
        model.load_model(str(MODEL_PATH))
        schema = json.loads(MODEL_SCHEMA_PATH.read_text())
        _, groups = build_content_features([{"parent_asin": "__schema_check__"}])
        expected = groups["cat"] + groups["num"]
        if (schema.get("features") != expected
                or schema.get("cat_features") != groups["cat"]
                or schema.get("feature_builder") != "recsys.utils.build_content_features"
                or model.feature_names_ != expected
                or model.get_cat_feature_indices() != [expected.index(col) for col in groups["cat"]]
                or list(model.classes_) != [0, 1]):
            raise ValueError("Model, schema and content feature builder are incompatible")
        app.state.model, app.state.model_schema = model, schema
    except Exception:
        logger.exception("E-commerce model could not be loaded; /predict is unavailable")
    yield


app = FastAPI(title="ML model API: Docker and MLOps practicals", lifespan=lifespan)


class SearchRequest(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    num: int = Field(default=5, ge=1, le=20)


class SearchResult(BaseModel):
    content: str
    asin: str


@app.post("/search", response_model=list[SearchResult])
def search_reviews(payload: SearchRequest, request: Request):
    try:
        result = search(
            request.app.state.search_index, payload.text, limit=payload.num,
            conf=request.app.state.search_auth, raise_on_error=True,
        )
    except (requests.ConnectionError, requests.Timeout):
        raise HTTPException(status_code=503, detail="Search temporarily unavailable") from None
    except requests.HTTPError as exc:
        status = 503 if exc.response is not None and exc.response.status_code >= 500 else 502
        raise HTTPException(status_code=status, detail="Search engine request failed") from None
    except (requests.RequestException, ValueError):
        raise HTTPException(status_code=502, detail="Invalid search engine response") from None
    try:
        hits = result["hits"]["hits"]
        if not isinstance(hits, list):
            raise ValueError("Expected a list of hits")
        results = []
        for hit in hits[:payload.num]:
            source = hit["_source"]
            content, asin = source["content"], source["asin"]
            if not isinstance(content, str) or not isinstance(asin, str):
                raise ValueError("Invalid document fields")
            results.append(SearchResult(content=content[:1000], asin=asin))
        return results
    except (KeyError, TypeError, ValueError):
        raise HTTPException(status_code=502, detail="Invalid search engine response") from None


class PredictRequest(BaseModel):
    """Raw product metadata; the server constructs the same 22 training features."""
    model_config = ConfigDict(extra="forbid")

    parent_asin: str = Field(default="__request__", min_length=1, max_length=200)
    title: str = Field(default="", max_length=10000)
    main_category: str | None = None
    categories: list[str | list[str]] | None = None
    store: str | None = None
    price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    details: dict[str, JsonValue] = Field(default_factory=dict)
    description: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    images: list[dict[str, str | None]] = Field(default_factory=list)


class PredictResponse(BaseModel):
    prediction: int = Field(ge=0, le=1)
    probability: float = Field(ge=0, le=1, description="Score for an observed review in the sampled classification task; not purchase probability")


@app.get("/ping")
def ping():
    """Liveness only: this does not mean the model is ready for inference."""
    return {"message": "pong"}


@app.get("/classifier/")
def classify(
    request: Request,
    x1: float = Query(..., description="Feature 1: call_diff", allow_inf_nan=False),
    x2: float = Query(..., description="Feature 2: sms_diff", allow_inf_nan=False),
    x3: float = Query(..., description="Feature 3: traffic_diff", allow_inf_nan=False),
):
    """Predict customer segmentation using the model from the Docker lesson."""
    model = request.app.state.classifier_model
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Segmentation model is missing. Run make run-train and restart the API.",
        )
    features = np.array([[x1, x2, x3]])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    return {
        "prediction": int(prediction),
        "features": {
            "x1_call_diff": x1,
            "x2_sms_diff": x2,
            "x3_traffic_diff": x3,
        },
        "probabilities": {
            f"class_{i}": float(probability)
            for i, probability in enumerate(probabilities)
        },
    }


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={503: {"description": "Compatible model or feature schema is unavailable"}},
)
def predict(payload: PredictRequest, request: Request):
    """Predict from product metadata, with preprocessing shared with training."""
    model = request.app.state.model
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="E-commerce model unavailable. Run make run-sagemaker-train and restart the API.",
        )
    frame, _ = build_content_features([payload.model_dump()])
    schema = request.app.state.model_schema
    pool = Pool(frame.loc[:, schema["features"]], cat_features=schema["cat_features"])
    probability = float(model.predict_proba(pool)[0, 1])
    return PredictResponse(prediction=int(probability >= 0.5), probability=probability)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
