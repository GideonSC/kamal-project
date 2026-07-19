from datetime import datetime

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from app import db
from app.ml import LOCATION_TIERS, PROPERTY_TYPES, CITIES, ValuationInput, load_model, predict_price
from app.models import PredictionRecord, Property


main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    return render_template("index.html")


@main_bp.route("/dashboard")
@login_required
def dashboard():
    records = (
        PredictionRecord.query.filter_by(user_id=current_user.id)
        .order_by(PredictionRecord.created_at.desc())
        .limit(5)
        .all()
    )
    properties_count = Property.query.filter_by(user_id=current_user.id).count()
    predictions_count = PredictionRecord.query.filter_by(user_id=current_user.id).count()
    return render_template(
        "dashboard.html",
        records=records,
        properties_count=properties_count,
        predictions_count=predictions_count,
    )


@main_bp.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    result = None
    error_message = None
    current_year = datetime.utcnow().year
    if request.method == "POST":
        try:
            property_name = request.form.get("property_name", "").strip()
            address = request.form.get("address", "").strip()
            city = request.form.get("city", "").strip()
            state = request.form.get("state", "").strip()
            zipcode = request.form.get("zipcode", "").strip()
            property_type = request.form.get("property_type", "").strip()
            location_tier = request.form.get("location_tier", "").strip()

            area_sqft = float(request.form.get("area_sqft", "0"))
            bedrooms = int(request.form.get("bedrooms", "0"))
            bathrooms = float(request.form.get("bathrooms", "0"))
            year_built = int(request.form.get("year_built", "0"))

            if not property_name or not city or not state:
                raise ValueError("Property name, city, and state are required.")
            if property_type not in PROPERTY_TYPES:
                raise ValueError("Invalid property type.")
            if location_tier not in LOCATION_TIERS:
                raise ValueError("Invalid location tier.")
            if city not in CITIES:
                raise ValueError("Invalid city selection.")
            if year_built < 1800 or year_built > current_year:
                raise ValueError("Year built is out of range.")
            if area_sqft <= 0 or bedrooms <= 0 or bathrooms <= 0:
                raise ValueError("Area, bedrooms, and bathrooms must be positive.")

            valuation_input = ValuationInput(
                area_sqft=area_sqft,
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                year_built=year_built,
                property_type=property_type,
                city=city,
                location_tier=location_tier,
            )

            model_artifact = load_model(current_app.config["MODEL_PATH"])
            predicted_price = predict_price(model_artifact, valuation_input)

            property_row = Property(
                user_id=current_user.id,
                property_name=property_name,
                address=address,
                city=city,
                state=state,
                zipcode=zipcode,
                property_type=property_type,
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                area_sqft=area_sqft,
                year_built=year_built,
                location_tier=location_tier,
            )
            db.session.add(property_row)
            db.session.flush()

            prediction_record = PredictionRecord(
                user_id=current_user.id,
                property_id=property_row.id,
                predicted_price=predicted_price,
                model_version=model_artifact.get("version", "v1"),
            )
            db.session.add(prediction_record)
            db.session.commit()

            result = {
                "price": predicted_price,
                "metrics": model_artifact.get("metrics", {}),
                "property_id": property_row.id,
            }
            flash("Property valuation completed successfully.", "success")
        except ValueError as exc:
            db.session.rollback()
            error_message = str(exc)
            flash(str(exc), "danger")
        except Exception as exc:
            db.session.rollback()
            current_app.logger.exception("Valuation failed")
            if current_app.debug:
                error_message = f"{exc.__class__.__name__}: {exc}"
                flash(error_message, "danger")
            else:
                error_message = "Unable to calculate a valuation right now."
                flash(error_message, "danger")

    return render_template(
        "predict.html",
        result=result,
        error_message=error_message,
        property_types=PROPERTY_TYPES,
        location_tiers=LOCATION_TIERS,
        cities=CITIES,
        current_year=current_year,
    )


@main_bp.route("/history")
@login_required
def history():
    records = (
        PredictionRecord.query.filter_by(user_id=current_user.id)
        .order_by(PredictionRecord.created_at.desc())
        .all()
    )
    return render_template("history.html", records=records)
