from fastapi.testclient import TestClient

from app.main import app


def test_predict_returns_one_prediction_per_prior() -> None:
    client = TestClient(app)
    response = client.post(
        "/predict",
        json={
            "challenge_id": "relevant-priors-v1",
            "schema_version": 1,
            "cases": [
                {
                    "case_id": "1001016",
                    "patient_id": "606707",
                    "patient_name": "Andrews, Micheal",
                    "current_study": {
                        "study_id": "3100042",
                        "study_description": "MRI BRAIN STROKE LIMITED WITHOUT CONTRAST",
                        "study_date": "2026-03-08",
                    },
                    "prior_studies": [
                        {
                            "study_id": "2453245",
                            "study_description": "MRI BRAIN STROKE LIMITED WITHOUT CONTRAST",
                            "study_date": "2020-03-08",
                        },
                        {
                            "study_id": "992654",
                            "study_description": "CT HEAD WITHOUT CNTRST",
                            "study_date": "2021-03-08",
                        },
                    ],
                }
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "predictions": [
            {"case_id": "1001016", "study_id": "2453245", "predicted_is_relevant": True},
            {"case_id": "1001016", "study_id": "992654", "predicted_is_relevant": True},
        ]
    }
