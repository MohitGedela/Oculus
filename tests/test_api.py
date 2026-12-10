from fastapi.testclient import TestClient

from webapp.server import app


def test_analyse_rejects_invalid_upload():
    client = TestClient(app)
    response = client.post("/api/analyse", files={"image": ("bad.jpg", b"invalid", "image/jpeg")})

    assert response.status_code == 400
    assert response.json() == {"error": "Could not read that image. Use JPG or PNG."}
