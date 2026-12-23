from flask import Blueprint

from pipeline.api.errors import error_response

bp = Blueprint("payment", __name__, url_prefix="/payment")


@bp.route("/process", methods=["POST"])
def process_payment():
    # Fails closed (#4): no gateway, no auth, no ledger yet. Replaced in R3/R4.
    return error_response(501, "not_implemented", "payment processing is not implemented")
