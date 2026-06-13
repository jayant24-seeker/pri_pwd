import os
import random
import time
import uuid
from datetime import datetime, timezone
import enum

# ── Environment Configurations (Must load before initialization) ──────────────
from dotenv import load_dotenv

load_dotenv()

from flask import (
    Flask, render_template, request, jsonify,
    session, redirect, url_for, flash,
)
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import Integer, String, Text, DateTime, ForeignKey
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

# ── Optional third-party integrations ────────────────────────────────────────
try:
    from google import genai
    from google.genai import types

    _GENAI_AVAILABLE = True
except ImportError:
    _GENAI_AVAILABLE = False

try:
    from twilio.rest import Client as TwilioClient

    _TWILIO_AVAILABLE = True
except ImportError:
    _TWILIO_AVAILABLE = False

# =============================================================================

# CONFIGURATION

# =============================================================================

app = Flask(__name__)

# ── Secrets: read from environment variables, never hard-coded ────────────────
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-change-in-production')

TWILIO_SID = os.environ.get('TWILIO_SID', '')
TWILIO_AUTH_TOKEN = os.environ.get('TWILIO_AUTH_TOKEN', '')
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY', '')

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
OTP_TTL_SECONDS = 180

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get(
    'DATABASE_URL', 'sqlite:///citizenconnect.db'
)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Twilio client ─────────────────────────────────────────────────────────────
twilio_client = None
if _TWILIO_AVAILABLE and TWILIO_SID and TWILIO_AUTH_TOKEN:
    twilio_client = TwilioClient(TWILIO_SID, TWILIO_AUTH_TOKEN)
else:
    print('WARNING: Twilio not configured — OTP functionality disabled.')

# ── Gemini AI Status Toggle ───────────────────────────────────────────────────
if not GOOGLE_API_KEY:
    _GENAI_AVAILABLE = False
    print('WARNING: Gemini AI not configured — AI features disabled.')


# =============================================================================
# DATABASE MODELS
# =============================================================================


class Base(DeclarativeBase):
    pass


db = SQLAlchemy(model_class=Base)
db.init_app(app)


class Citizen(db.Model):
    __tablename__ = 'citizens'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    full_name: Mapped[str] = mapped_column(String(250), nullable=False)
    phone_number: Mapped[str] = mapped_column(String(15), unique=True, nullable=False)
    alt_phone_number: Mapped[str] = mapped_column(String(15), nullable=True)
    permanent_address: Mapped[str] = mapped_column(Text, nullable=False)
    current_address: Mapped[str] = mapped_column(Text, nullable=True)
    password: Mapped[str] = mapped_column(String(250), nullable=False)


class Staff(db.Model):
    __tablename__ = 'staff'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    full_name: Mapped[str] = mapped_column(String(250), nullable=False)
    phone_number: Mapped[str] = mapped_column(String(15), unique=True, nullable=False)
    sector: Mapped[str] = mapped_column(String(250), nullable=False)
    proof_path: Mapped[str] = mapped_column(String(250), nullable=False)
    password: Mapped[str] = mapped_column(String(250), nullable=False)


class ComplaintStatus(enum.Enum):
    PENDING = 'Pending'
    IN_PROGRESS = 'In Progress'
    RESOLVED = 'Resolved'
    REJECTED = 'Rejected'


class Complaint(db.Model):
    __tablename__ = 'complaints'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    citizen_id: Mapped[int] = mapped_column(Integer, ForeignKey('citizens.id'), nullable=False)
    staff_id: Mapped[int] = mapped_column(Integer, ForeignKey('staff.id'), nullable=True)
    issue_type: Mapped[str] = mapped_column(String(250), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    image_path: Mapped[str] = mapped_column(String(250), nullable=True)
    gps_location: Mapped[str] = mapped_column(String(250), nullable=False)
    pincode: Mapped[str] = mapped_column(String(10), nullable=False)
    status: Mapped[ComplaintStatus] = mapped_column(
        db.Enum(ComplaintStatus), default=ComplaintStatus.PENDING, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )
    last_updated: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


with app.app_context():
    db.create_all()


# =============================================================================
# HELPERS
# =============================================================================


def allowed_file(filename: str) -> bool:
    return (
            '.' in filename
            and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def generate_ai_description(issue_type: str, location: str, pincode: str) -> str:
    """Generate a formal complaint description via Gemini, with a plain fallback."""
    if not _GENAI_AVAILABLE:
        return f'Issue: {issue_type}. Location: {location}, Pincode: {pincode}.'
    try:
        client = genai.Client()
        prompt = (
            f"Generate a formal, detailed complaint description for a civic issue. "
            f"The issue type is '{issue_type}'. "
            f"It is located at '{location}' with the pincode '{pincode}'. "
            f"The description should be a concise paragraph of 2-3 sentences, "
            f"suitable for a government work order. Start directly, no preamble."
        )
        response = client.models.generate_content(
            model='gemini-1.5-flash',
            contents=prompt,
        )
        return response.text.strip()
    except Exception as exc:
        print(f'Gemini API description generation error: {exc}')
        return f'Issue: {issue_type}. Location: {location}, Pincode: {pincode}.'


def _send_whatsapp_otp(phone_number: str, otp: str) -> bool:
    """Send OTP via Twilio WhatsApp. Returns True on success."""
    if not twilio_client:
        return False
    try:
        msg = twilio_client.messages.create(
            body=f'Your CitizenConnect verification code is: {otp}',
            from_='whatsapp:+14155238886',
            to=f'whatsapp:+91{phone_number}',
        )
        print(f'OTP sent to {phone_number}. SID: {msg.sid}')
        return True
    except Exception as exc:
        print(f'Twilio error: {exc}')
        return False


# =============================================================================
# PAGE ROUTES
# =============================================================================


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/ask')
def sign_ask():
    return render_template('sign_asker.html')


@app.route('/login')
def login_page():
    return render_template('login.html')


@app.route('/signup-citizen')
def signup_citizen_page():
    return render_template('sign_in_citizen.html')


@app.route('/signup-staff')
def signup_staff_page():
    return render_template('sign_asker_govt.html')


@app.route('/citizen-dashboard')
def citizen_dashboard():
    if 'citizen_id' not in session:
        flash('You must be logged in to view the dashboard.', 'warning')
        return redirect(url_for('login_page'))
    return render_template('citizen_dashboard.html')


@app.route('/staff-dashboard')
def staff_dashboard():
    if 'staff_id' not in session:
        flash('You must be logged in as staff to view this page.', 'warning')
        return redirect(url_for('login_page'))
    return render_template('staff.html')


# =============================================================================
# REGISTRATION ROUTES
# =============================================================================


@app.route('/register-staff', methods=['POST'])
def register_staff():
    new_staff = Staff(
        full_name=request.form.get('name'),
        phone_number=request.form.get('phone'),
        sector=request.form.get('sector'),
        proof_path=request.form.get('proof', ''),
        password=generate_password_hash(request.form.get('password', '')),
    )
    try:
        db.session.add(new_staff)
        db.session.commit()
        flash('Staff registration successful! Please log in.', 'success')
        return redirect(url_for('login_page'))
    except IntegrityError:
        db.session.rollback()
        flash('This phone number is already registered.', 'error')
        return redirect(url_for('signup_staff_page'))
    except Exception as exc:
        db.session.rollback()
        print(f'Staff registration error: {exc}')
        flash('An unexpected error occurred.', 'error')
        return redirect(url_for('signup_staff_page'))


@app.route('/register-citizen', methods=['POST'])
def register_citizen():
    new_citizen = Citizen(
        full_name=request.form.get('fullName'),
        phone_number=request.form.get('phone'),
        alt_phone_number=request.form.get('altPhone') or None,
        permanent_address=request.form.get('permanentAddress'),
        current_address=request.form.get('currentAddress') or None,
        password=generate_password_hash(request.form.get('password', '')),
    )
    try:
        db.session.add(new_citizen)
        db.session.commit()
        flash('Registration successful! You can now log in.', 'success')
        return redirect(url_for('login_page'))
    except IntegrityError:
        db.session.rollback()
        flash('This phone number is already registered.', 'error')
        return redirect(url_for('signup_citizen_page'))
    except Exception as exc:
        db.session.rollback()
        print(f'Citizen registration error: {exc}')
        flash('An unexpected error occurred.', 'error')
        return redirect(url_for('signup_citizen_page'))


# =============================================================================
# OTP API
# =============================================================================


@app.route('/send-otp', methods=['POST'])
def send_otp():
    phone_number = request.form.get('phone', '').strip()

    if not phone_number or len(phone_number) != 10 or not phone_number.isdigit():
        return jsonify({'success': False, 'error': 'Invalid phone number format.'}), 400

    otp = str(random.randint(100_000, 999_999))
    session['phone_to_verify'] = phone_number
    session['otp'] = otp
    session['otp_time'] = time.time()

    print(f'--- REGISTRATION OTP for {phone_number}: {otp} ---')

    if not _send_whatsapp_otp(phone_number, otp):
        return jsonify({
            'success': True,
            'message': 'OTP generated (Twilio sandbox fallback — check server runtime terminal logs).',
        })

    return jsonify({'success': True, 'message': 'OTP sent successfully.'})


@app.route('/verify-otp', methods=['POST'])
def verify_otp():
    phone_entered = request.form.get('phone', '').strip()
    otp_entered = request.form.get('otp', '').strip()
    saved_otp = session.get('otp')
    saved_phone = session.get('phone_to_verify')
    otp_time = session.get('otp_time', 0)

    def _clear_otp_session():
        for key in ('otp', 'otp_time', 'phone_to_verify'):
            session.pop(key, None)

    if not saved_otp or not saved_phone:
        return jsonify({'verified': False, 'error': 'No OTP generated. Please request a new one.'}), 400
    if phone_entered != saved_phone:
        return jsonify({'verified': False, 'error': 'Phone number mismatch.'}), 400
    if time.time() - otp_time > OTP_TTL_SECONDS:
        _clear_otp_session()
        return jsonify({'verified': False, 'error': 'OTP expired. Please request a new one.'}), 400
    if otp_entered != saved_otp:
        return jsonify({'verified': False, 'error': 'Incorrect OTP.'}), 401

    _clear_otp_session()
    return jsonify({'verified': True})


# =============================================================================
# LOGIN & PASSWORD RESET API
# =============================================================================


@app.route('/api/login', methods=['POST'])
def direct_login():
    data = request.get_json(silent=True) or {}
    phone = data.get('phone', '').strip()
    password = data.get('password', '')
    user_type = data.get('user_type', '')

    if not all([phone, password, user_type]):
        return jsonify({'success': False, 'error': 'Missing required fields.'}), 400

    user = None
    if user_type == 'citizen':
        user = db.session.scalar(db.select(Citizen).where(Citizen.phone_number == phone))
    elif user_type == 'staff':
        user = db.session.scalar(db.select(Staff).where(Staff.phone_number == phone))
    else:
        return jsonify({'success': False, 'error': 'Invalid user type.'}), 400

    if not (user and check_password_hash(user.password, password)):
        return jsonify({'success': False, 'error': 'Invalid phone number or password.'}), 401

    if user_type == 'citizen':
        session['citizen_id'] = user.id
        redirect_url = url_for('citizen_dashboard')
    else:
        session['staff_id'] = user.id
        redirect_url = url_for('staff_dashboard')

    return jsonify({'success': True, 'redirect_url': redirect_url})


@app.route('/api/password-reset/send-otp', methods=['POST'])
def send_reset_otp():
    data = request.get_json(silent=True) or {}
    phone = data.get('phone', '').strip()
    user = db.session.scalar(db.select(Citizen).where(Citizen.phone_number == phone))

    if not user:
        print(f'Password reset attempt for non-existent number: {phone}')
        return jsonify({'success': True})

    otp = str(random.randint(100_000, 999_999))
    session['reset_otp'] = otp
    session['user_id_for_reset'] = user.id

    print(f'--- RESET OTP for {phone}: {otp} ---')
    _send_whatsapp_otp(phone, otp)

    return jsonify({'success': True})


@app.route('/api/password-reset/verify-otp', methods=['POST'])
def verify_reset_otp():
    data = request.get_json(silent=True) or {}
    otp_entered = data.get('otp', '').strip()
    if otp_entered and otp_entered == session.get('reset_otp'):
        session['can_reset_password'] = True
        return jsonify({'success': True})
    return jsonify({'success': False, 'error': 'Invalid OTP.'})


@app.route('/api/password-reset/set-new', methods=['POST'])
def set_new_password():
    if not session.get('can_reset_password'):
        return jsonify({'success': False, 'error': 'Unauthorized. Please verify OTP first.'}), 403

    data = request.get_json(silent=True) or {}
    new_password = data.get('password', '')
    user_id = session.get('user_id_for_reset')
    user = db.session.get(Citizen, user_id)

    if not (user and new_password):
        return jsonify({'success': False, 'error': 'An error occurred.'}), 400

    user.password = generate_password_hash(new_password)
    db.session.commit()
    for key in ('reset_otp', 'user_id_for_reset', 'can_reset_password'):
        session.pop(key, None)
    return jsonify({'success': True, 'message': 'Password updated successfully.'})


# =============================================================================
# COMPLAINT API
# =============================================================================


@app.route('/api/analyze-image', methods=['POST'])
def analyze_image():
    """Analyze the uploaded photo proof via Gemini to determine type and department."""
    if 'citizen_id' not in session:
        return jsonify({'success': False, 'error': 'Authentication required.'}), 401

    uploaded = request.files.get('photo_proof')
    if not uploaded or not uploaded.filename:
        return jsonify({'success': False, 'error': 'No file uploaded.'}), 400

    if not allowed_file(uploaded.filename):
        return jsonify({'success': False, 'error': 'Invalid file type.'}), 400

    if not _GENAI_AVAILABLE:
        return jsonify({'success': False, 'error': 'AI analyzer service is currently offline.'}), 503

    try:
        img_bytes = uploaded.read()
        client = genai.Client()

        prompt = (
            "Analyze this civic complaint image. Identify which issue it closely matches from this exact list: "
            "['Broken Pothole', 'Garbage Overflow', 'Streetlight Not Working']. "
            "Determine which city department is responsible (e.g., 'Public Works Department (PWD)', "
            "'Sanitation Department', 'Electricity Board'). "
            "Provide a brief, formal description. "
            "Return the answer strictly as a valid JSON object without markdown wrappers, matching this format: "
            "{\"issue_type\": \"...\", \"department\": \"...\", \"description\": \"...\"}"
        )

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type=uploaded.content_type),
                prompt
            ]
        )

        clean_text = response.text.strip().replace("```json", "").replace("```", "").strip()

        import json
        analysis_result = json.loads(clean_text)

        return jsonify({
            'success': True,
            'issue_type': analysis_result.get('issue_type', 'Broken Pothole'),
            'department': analysis_result.get('department', 'Municipal Authority'),
            'description': analysis_result.get('description', '')
        })

    except Exception as exc:
        print(f"Gemini Analysis Error: {exc}")
        return jsonify({'success': False, 'error': 'Failed to process image with AI.'}), 500


@app.route('/lodge-complaint', methods=['POST'])
def lodge_complaint():
    if 'citizen_id' not in session:
        return jsonify({'success': False, 'error': 'Authentication required.'}), 401

    citizen_id = session['citizen_id']
    issue_type = request.form.get('issue_type', '').strip()
    pincode = request.form.get('pincode', '').strip()
    gps_location = request.form.get('gps_location', '').strip()

    if not all([issue_type, pincode, gps_location]):
        return jsonify({'success': False, 'error': 'Please fill all required fields.'}), 400

    ai_description = generate_ai_description(issue_type, gps_location, pincode)

    image_path = None
    uploaded = request.files.get('photo_proof')
    if uploaded and uploaded.filename and allowed_file(uploaded.filename):
        filename = secure_filename(uploaded.filename)
        unique_fn = f'{uuid.uuid4().hex}_{filename}'
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_fn)
        uploaded.save(save_path)
        image_path = save_path

    try:
        complaint = Complaint(
            citizen_id=citizen_id,
            issue_type=issue_type,
            description=ai_description,
            image_path=image_path,
            gps_location=gps_location,
            pincode=pincode,
            status=ComplaintStatus.PENDING,
        )
        db.session.add(complaint)
        db.session.commit()
        track_id = f'CZN-{complaint.id:03d}-{random.randint(100, 999)}'
        return jsonify({'success': True, 'track_id': track_id})
    except Exception as exc:
        db.session.rollback()
        print(f'Complaint DB error: {exc}')
        return jsonify({'success': False, 'error': 'A server error occurred.'}), 500


@app.route('/get-location-by-pincode', methods=['POST'])
def get_location_by_pincode():
    pincode = (request.json or {}).get('pincode', '').strip()
    if not pincode:
        return jsonify({'success': False, 'error': 'Pincode is required.'}), 400
    try:
        from pypinindia import get_pincode_info
        data = get_pincode_info(pincode)
        if not data:
            return jsonify({'success': False, 'error': 'Pincode not found.'}), 404
        office = data[0]
        location = {'city': office.get('districtname'), 'state': office.get('statename')}
        return jsonify({'success': True, 'location': location})
    except ImportError:
        return jsonify({'success': False, 'error': 'Location service not installed.'}), 503
    except Exception as exc:
        print(f'Pincode lookup error: {exc}')
        return jsonify({'success': False, 'error': 'Failed to connect to location service.'}), 500


# =============================================================================
# LOGOUT
# =============================================================================


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'success')
    return redirect(url_for('home'))


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    app.run(debug=True, port=5003)