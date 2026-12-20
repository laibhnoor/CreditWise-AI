import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_tmp.db")
from fastapi.testclient import TestClient

from api.main import app

GOOD = dict(LIMIT_BAL=50000, SEX=2, EDUCATION=2, MARRIAGE=1, AGE=35,
            PAY_1=-1, PAY_2=-1, PAY_3=-1, PAY_4=-1, PAY_5=-1, PAY_6=-1,
            BILL_AMT1=1000, BILL_AMT2=1000, BILL_AMT3=1000, BILL_AMT4=1000, BILL_AMT5=1000, BILL_AMT6=1000,
            PAY_AMT1=1000, PAY_AMT2=1000, PAY_AMT3=1000, PAY_AMT4=1000, PAY_AMT5=1000, PAY_AMT6=1000)
RISKY = {**GOOD, "PAY_1": 3, "PAY_2": 3, "PAY_3": 3, "PAY_4": 2, "PAY_5": 2, "PAY_6": 2,
         "BILL_AMT1": 49000, "PAY_AMT1": 0, "PAY_AMT2": 0}


def test_all():
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert "test_metrics" in c.get("/model-info").json()
        lo = c.post("/predict", json=GOOD).json()
        hi = c.post("/predict", json=RISKY).json()
        assert 0 <= lo["probability_of_default"] <= 1
        assert hi["probability_of_default"] > lo["probability_of_default"]
        assert len(hi["top_factors"]) == 5
        assert c.post("/predict", json={**GOOD, "AGE": 5}).status_code == 422
        b = c.post("/predict/batch", json={"applicants": [GOOD, RISKY]}).json()
        assert len(b) == 2
        assert lo["id"] and c.get(f"/predictions/{lo['id']}").json()["risk_band"] == lo["risk_band"]
        assert c.get("/predictions").json()["total"] >= 2
        assert c.get("/stats").json()["total"] >= 2
        assert c.get("/predictions/999999").status_code == 404
