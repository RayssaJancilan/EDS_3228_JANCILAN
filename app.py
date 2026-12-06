"""Flask entry point for the AIP-02 GPU Thermal Throttling research application.

Authentication, database and form handling continue the Laboratory Activity 10
application. Research processing lives in the ``analysis`` package.
"""
import logging
import os
import secrets
from urllib.parse import urljoin, urlparse

from flask import (Flask, abort, flash, jsonify, redirect, render_template, request,
                   send_file, send_from_directory, url_for)
from flask_login import LoginManager, current_user, login_required, login_user, logout_user
from flask_wtf.csrf import CSRFError, CSRFProtect
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy import inspect

from analysis import PipelineError, config, load_cached_results, run_pipeline
from forms import LoginForm, RegisterForm
from models import User, db

csrf = CSRFProtect()
login_manager = LoginManager()
login_manager.login_view = "login"
login_manager.login_message = "Sign in to open the research dashboard."
login_manager.login_message_category = "warning"
login_manager.session_protection = "strong"

OUTPUT_KINDS = {"static": config.FIGURE_DIR, "animations": config.ANIMATION_DIR, "tables": config.TABLE_DIR}
log = logging.getLogger("eds")


def _load_secret_key(instance_path):
    """Secret key from the SECRET_KEY environment variable, else a private file.

    The generated file lives in ``instance/`` (git-ignored), never in source code.
    """
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    key_file = os.path.join(instance_path, "secret_key")
    if not os.path.exists(key_file):
        with open(key_file, "w", encoding="utf-8") as handle:
            handle.write(secrets.token_hex(32))
    with open(key_file, encoding="utf-8") as handle:
        return handle.read().strip()


def _is_safe_next(target):
    if not target:
        return False
    host = urlparse(request.host_url)
    dest = urlparse(urljoin(request.host_url, target))
    return dest.scheme in ("http", "https") and host.netloc == dest.netloc


def _fmt(value, digits=2):
    if value is None:
        return "n/a"
    try:
        return f"{value:,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)

def _ensure_schema(app):
    """Create tables. If an old Activity 10 users table is found, back it up and rebuild."""
    with app.app_context():
        inspector = inspect(db.engine)
        if inspector.has_table("users"):
            have = {col["name"] for col in inspector.get_columns("users")}
            need = {col.name for col in User.__table__.columns}
            if not need.issubset(have):
                path = db.engine.url.database
                db.session.remove()
                db.engine.dispose()
                if path and path != ":memory:" and os.path.exists(path):
                    os.replace(path, path + ".old")  # old accounts are kept as app.db.old
                    app.logger.warning("Old users table found; moved %s to %s.old", path, path)
        db.create_all()

def create_app(test_config=None):
    app = Flask(__name__, instance_relative_config=True)
    os.makedirs(app.instance_path, exist_ok=True)
    app.config.from_mapping(
        SECRET_KEY=_load_secret_key(app.instance_path),
        SQLALCHEMY_DATABASE_URI="sqlite:///" + os.path.join(app.instance_path, "app.db"),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        WTF_CSRF_TIME_LIMIT=3600,
        MAX_CONTENT_LENGTH=64 * 1024,
    )
    if test_config:
        app.config.update(test_config)

    db.init_app(app)
    csrf.init_app(app)
    login_manager.init_app(app)
    app.jinja_env.filters["fmt"] = _fmt
    _ensure_schema(app)

    @login_manager.user_loader
    def load_user(user_id):
        try:
            return db.session.get(User, int(user_id))
        except (TypeError, ValueError):
            return None

    @app.context_processor
    def inject_globals():
        logo = os.path.join(app.static_folder, "images", "TUP.png")  
        return {"has_logo": os.path.exists(logo), "topic": config.TOPIC, "source": config.SOURCE,
                "group_labels": config.GROUP_LABELS, "throttle_labels": config.THROTTLE_FLAGS}

    @app.after_request
    def add_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        if current_user.is_authenticated and request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"  # protected pages are not cached
        return response

    # ------------------------------------------------------------- public pages
    @app.route("/")
    def home():
        return render_template("home.html")

    @app.route("/about")
    def about():
        return render_template("about.html", filter_spec=config.SUBSET_FILTER,
                               valid_ranges=config.VALID_RANGES, variables=config.VARIABLES)

    @app.route("/contact")
    def contact():
        return render_template("contact.html")

    # ---------------------------------------------------------- authentication
    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        form = RegisterForm()
        if form.validate_on_submit():
            user = User(email=form.email.data)
            user.set_password(form.password.data)
            db.session.add(user)
            try:
                db.session.commit()
            except IntegrityError:
                db.session.rollback()
                form.email.errors.append("An account with this email already exists. Sign in instead.")
            except SQLAlchemyError:
                db.session.rollback()
                log.exception("Registration failed")
                flash("The account could not be created. Try again in a moment.", "error")
            else:
                flash("Account created. Sign in to open the dashboard.", "success")
                return redirect(url_for("login"))
        elif request.method == "POST":
            flash("Fix the highlighted fields and try again.", "error")
        return render_template("register.html", form=form)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        form = LoginForm()
        if form.validate_on_submit():
            user = User.query.filter_by(email=form.email.data).first()
            if user and user.check_password(form.password.data):
                login_user(user)
                target = request.args.get("next")
                return redirect(target if _is_safe_next(target) else url_for("dashboard"))
            flash("Email or password is incorrect.", "error")  # same message for both cases
        elif request.method == "POST":
            flash("Fix the highlighted fields and try again.", "error")
        return render_template("login.html", form=form)

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        logout_user()  # the session ends before the confirmation page is shown
        return redirect(url_for("signed_out"))

    @app.route("/signed-out")
    def signed_out():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        return render_template("signed_out.html")

    # --------------------------------------------------------- protected pages
    @app.route("/dashboard")
    @login_required
    def dashboard():
        return render_template("dashboard.html", r=load_cached_results())

    @app.route("/dataset")
    @login_required
    def dataset():
        return render_template("dataset.html", r=load_cached_results())

    @app.route("/run-analysis", methods=["POST"])
    @login_required
    def run_analysis():
        try:
            result = run_pipeline()
        except PipelineError as exc:
            log.warning("Pipeline error: %s", exc)
            flash(f"Analysis could not run: {exc}", "error")
        except Exception:  # unexpected: log the traceback, show a safe message
            log.exception("Unexpected pipeline failure")
            flash("The analysis failed unexpectedly. Check the server log for details.", "error")
        else:
            flash(f"Analysis regenerated in {result['timing']['total_s']:.1f} s "
                  f"({result['n_observations']} observations).", "success")
        return redirect(request.referrer if request.referrer and _is_safe_next(request.referrer)
                        else url_for("dashboard"))

    @app.route("/outputs/<kind>/<path:filename>")
    @login_required
    def serve_output(kind, filename):
        folder = OUTPUT_KINDS.get(kind)
        if folder is None:
            abort(404)
        return send_from_directory(folder, filename)  # rejects paths outside the folder

    @app.route("/downloads/cleaned-data")
    @login_required
    def download_cleaned():
        if not config.CLEANED_FILE.exists():
            abort(404)
        return send_file(config.CLEANED_FILE, as_attachment=True, download_name="cleaned_subset.csv")

    @app.route("/api/results")
    @login_required
    def api_results():
        data = load_cached_results()
        if data is None:
            return jsonify({"error": "No results yet. Run the analysis first."}), 404
        return jsonify(data)

    # ---------------------------------------------------------------- errors
    def _error(code, title, message):
        return render_template("error.html", code=code, title=title, message=message), code

    @app.errorhandler(CSRFError)
    def csrf_error(_exc):
        return _error(400, "Session expired",
                      "The form expired or its security token was missing. Reload the page and try again.")

    @app.errorhandler(404)
    def not_found(_exc):
        return _error(404, "Page not found", "That page or file does not exist.")

    @app.errorhandler(405)
    def not_allowed(_exc):
        return _error(405, "Action not allowed", "That action must be sent from a button on the site.")

    @app.errorhandler(413)
    def too_large(_exc):
        return _error(413, "Request too large", "The submitted data was larger than allowed.")

    @app.errorhandler(500)
    def server_error(_exc):
        return _error(500, "Something went wrong", "The server hit an unexpected problem. Try again.")

    return app

app = create_app()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
