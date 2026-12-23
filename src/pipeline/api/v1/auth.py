from flask import Blueprint, jsonify

from pipeline.api.errors import error_response, require_json
from pipeline.core.db import db
from pipeline.identity.models import User

bp = Blueprint("auth", __name__, url_prefix="/auth")


@bp.route("/register", methods=["POST"])
def register():
    data = require_json("username", "email", "password")
    new_user = User(username=data["username"], email=data["email"], password=data["password"])
    db.session.add(new_user)
    db.session.commit()
    return jsonify({"message": "User registered successfully"}), 201


@bp.route("/login", methods=["POST"])
def login():
    # Disabled until Argon2id and sessions land (#51, #52): the old query used a plaintext column.
    return error_response(501, "not_implemented", "login is not implemented")
