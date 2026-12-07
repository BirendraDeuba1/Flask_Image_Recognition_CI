"""Locust capacity test for the Flask hand-sign digit app.

Start the app first (python app.py, port 9000), then run:
    locust -f test_capacity.py --headless -u 10 -r 2 --run-time 1m
           --host http://localhost:9000 --html locustreport.html
"""
from pathlib import Path

from locust import HttpUser, between, task

SAMPLE_IMAGE = Path(__file__).parent / "test_images" / "0" / "Sign 0 (21).jpeg"


class WebsiteUser(HttpUser):
    """A simulated user who opens the upload page and asks for predictions."""

    wait_time = between(1, 2)

    @task(1)
    def load_main(self):
        """GET the upload page."""
        self.client.get("/")

    @task(3)
    def predict_image_file(self):
        """POST the sample image to /prediction."""
        with SAMPLE_IMAGE.open("rb") as image:
            files = {"file": (SAMPLE_IMAGE.name, image, "image/jpeg")}
            self.client.post("/prediction", files=files)
