import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from src.api import app, load_model

@pytest.fixture(scope="module", autouse=True)
def init_test_api():
    """Ensures model is initialized for API testing."""
    load_model()

@pytest.fixture
def client():
    return TestClient(app)

@pytest.fixture
def sample_image_bytes():
    """Creates an in-memory sample RGB image for testing."""
    img = Image.new("RGB", (300, 300), color=(50, 150, 50))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer.getvalue()

def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert data["model_loaded"] is True

def test_classes_endpoint(client):
    response = client.get("/classes")
    assert response.status_code == 200
    data = response.json()
    assert "count" in data
    assert "classes" in data
    assert data["count"] > 0

def test_predict_endpoint(client, sample_image_bytes):
    files = [("files", ("test_pcb.jpg", sample_image_bytes, "image/jpeg"))]
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    data = response.json()
    assert "inference_time_ms" in data
    assert "batch_size" in data
    assert data["batch_size"] == 1
    assert "results" in data
    assert len(data["results"]) == 1
    result = data["results"][0]
    assert result["filename"] == "test_pcb.jpg"
    assert "detections" in result
