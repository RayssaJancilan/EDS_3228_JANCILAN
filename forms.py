"""Validated Flask-WTF forms (CSRF protection is built in)."""
from flask_wtf import FlaskForm
from wtforms import PasswordField, StringField, SubmitField
from wtforms.validators import EqualTo, InputRequired, Length, Regexp, ValidationError
from wtforms.validators import Email

from models import User


def _normalize_email(value):
    return value.strip().lower() if isinstance(value, str) else value


class RegisterForm(FlaskForm):
    email = StringField("Email", filters=[_normalize_email],
                        validators=[InputRequired(message="Enter your email address."),
                                    Email(message="Enter a valid email address, for example name@example.com."),
                                    Length(max=150, message="Email must be 150 characters or fewer.")])
    password = PasswordField("Password",
                             validators=[InputRequired(message="Choose a password."),
                                         Length(min=8, max=128, message="Use 8 to 128 characters."),
                                         Regexp(r"(?=.*[A-Za-z])(?=.*\d)",
                                                message="Include at least one letter and one number.")])
    confirm_password = PasswordField("Confirm password",
                                     validators=[InputRequired(message="Re-enter your password."),
                                                 EqualTo("password", message="Passwords do not match.")])
    submit = SubmitField("Create account")

    def validate_email(self, field):
        if User.query.filter_by(email=field.data).first():
            raise ValidationError("An account with this email already exists. Sign in instead.")


class LoginForm(FlaskForm):
    email = StringField("Email", filters=[_normalize_email],
                        validators=[InputRequired(message="Enter your email address."),
                                    Email(message="Enter a valid email address.")])
    password = PasswordField("Password", validators=[InputRequired(message="Enter your password.")])
    submit = SubmitField("Sign in")
