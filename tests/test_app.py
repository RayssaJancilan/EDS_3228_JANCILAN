"""Application tests: registration, login, logout, protected access, errors.

Requires the Flask packages in requirements.txt. Run: python -m unittest discover tests
"""
import re
import unittest

try:
    from app import create_app
    from models import db
    HAVE_FLASK = True
except ImportError:  # Flask extensions not installed
    HAVE_FLASK = False

PASSWORD = "Gpu12345"


@unittest.skipUnless(HAVE_FLASK, "Flask dependencies are not installed")
class AuthTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app({"TESTING": True, "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
                               "WTF_CSRF_ENABLED": False, "SECRET_KEY": "test-only"})
        self.client = self.app.test_client()

    def register(self, email="a@example.com", password=PASSWORD, confirm=None):
        return self.client.post("/register", data={"email": email, "password": password,
                                                   "confirm_password": confirm or password}, follow_redirects=True)

    def login(self, email="a@example.com", password=PASSWORD):
        return self.client.post("/login", data={"email": email, "password": password}, follow_redirects=True)

    def test_pages_render(self):
        for url in ("/", "/login", "/register", "/about", "/contact", "/signed-out"):
            self.assertEqual(self.client.get(url).status_code, 200, url)

    def test_registration_validation_and_duplicates(self):
        self.assertIn(b"Passwords do not match", self.register(confirm="Different1").data)
        self.assertIn(b"valid email", self.register(email="not-an-email").data)
        self.assertIn(b"at least one letter and one number", self.register(password="onlyletters", confirm="onlyletters").data)
        self.assertIn(b"Account created", self.register().data)
        self.assertIn(b"already exists", self.register().data)

    def test_password_is_hashed(self):
        from models import User
        self.register()
        with self.app.app_context():
            user = User.query.filter_by(email="a@example.com").first()
            self.assertNotIn(PASSWORD, user.password_hash)
            self.assertTrue(user.check_password(PASSWORD))

    def test_invalid_login_gives_readable_feedback(self):
        self.register()
        self.assertIn(b"Email or password is incorrect", self.login(password="Wrong1234").data)
        self.assertIn(b"Email or password is incorrect", self.login(email="nobody@example.com").data)

    def test_protected_routes_require_login(self):
        for url in ("/dashboard", "/dataset", "/api/results", "/outputs/static/fig1_temperature_vs_clock_scatter.png",
                    "/outputs/animations/anim1_time_series_reveal.html", "/downloads/cleaned-data"):
            response = self.client.get(url)
            self.assertEqual(response.status_code, 302, url)
            self.assertIn("/login", response.headers["Location"])
        self.assertEqual(self.client.post("/run-analysis").status_code, 302)

    def test_login_opens_dashboard_and_outputs(self):
        self.register()
        response = self.login()
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Throttle evidence", response.data)
        self.assertEqual(self.client.get("/outputs/static/fig1_temperature_vs_clock_scatter.png").status_code, 200)
        self.assertEqual(self.client.get("/api/results").status_code, 200)

    def test_outputs_reject_unknown_kind_and_traversal(self):
        self.register(); self.login()
        self.assertEqual(self.client.get("/outputs/secrets/x").status_code, 404)
        self.assertEqual(self.client.get("/outputs/tables/../../app.py").status_code, 404)

    def test_logout_requires_post_and_ends_session(self):
        self.register(); self.login()
        self.assertEqual(self.client.get("/logout").status_code, 405)
        response = self.client.post("/logout", follow_redirects=True)
        self.assertIn(b"You are signed out", response.data)
        self.assertEqual(self.client.get("/dashboard").status_code, 302)

    def test_open_redirect_is_blocked(self):
        self.register()
        response = self.client.post("/login?next=https://evil.example/", data={"email": "a@example.com", "password": PASSWORD})
        self.assertTrue(response.headers["Location"].endswith("/dashboard"))

    def test_csrf_enforced_when_enabled(self):
        app = create_app({"TESTING": True, "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:", "SECRET_KEY": "test-only"})
        client = app.test_client()
        response = client.post("/login", data={"email": "a@example.com", "password": PASSWORD})
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Session expired", response.data)

    def test_unknown_page_shows_error_page(self):
        response = self.client.get("/no-such-page")
        self.assertEqual(response.status_code, 404)
        self.assertIn(b"Page not found", response.data)

    def test_analysis_error_is_reported_not_raised(self):
        from unittest import mock
        from analysis import PipelineError
        self.register(); self.login()
        with mock.patch("app.run_pipeline", side_effect=PipelineError("column missing")):
            response = self.client.post("/run-analysis", follow_redirects=True)
        self.assertIn(b"Analysis could not run: column missing", response.data)


if __name__ == "__main__":
    unittest.main()
