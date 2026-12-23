"""Skin cancer classification using ResNet-50 (Flask web app).

This is the original 2024-25 app: same pages, same flow (pick an image, press Analyse),
same OpenCV views, treatment suggestions and Telegram alerts. What differs from the very first
version is about safety:
  * passwords are stored hashed, and existing plain-text passwords are hashed on start-up
  * the database queries use placeholders, so login can't be bypassed with SQL injection
  * the Telegram bot token lives in the .env file instead of inside this code
  * the image, result and graph pages need a login
  * the picked image is really uploaded, so it can come from any folder, and each upload gets
    its own private folder instead of overwriting files that every visitor could see

Run:  python app.py   ->  http://127.0.0.1:5000
"""
import io
import os
import secrets
import shutil
import sqlite3
from functools import wraps

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from flask import Flask, abort, redirect, render_template, request, send_from_directory, session, url_for
from PIL import Image
from werkzeug.security import check_password_hash, generate_password_hash

from classifier import SkinLesionClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)  # the paths below (uploads/, models/, user_data.db) are relative, as in the original
load_dotenv(os.path.join(BASE_DIR, '.env'))

DB_PATH = os.getenv('DB_PATH', 'user_data.db')
UPLOAD_DIR = 'uploads'
MAX_UPLOAD_MB = 10
MAX_PIXELS = 40_000_000  # refuses tiny files that unpack into gigantic images
MODEL_PATH = os.getenv('MODEL_PATH', 'models/ResNet50_model.h5')

# Loads the trained model. classifier.py also reads .h5 files saved by older Keras versions.
classifier = SkinLesionClassifier(MODEL_PATH, 'models/class_names.json')
class_names = classifier.class_names


def predict_image(image):
    result = classifier.predict(image)
    return result['label'], result['confidence']


# ---------------------------------------------------------------- Telegram
CHATS_FILE = 'telegram_chats.txt'  # chat IDs found automatically are remembered here
TELEGRAM_LOG = 'telegram.log'      # what happened with each Telegram message (never contains the token)


def tg_log(*parts):
    line = ' '.join(str(p) for p in parts)
    print(line)
    with open(TELEGRAM_LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def check_telegram():
    """At start-up, tell whether the token in .env is accepted by Telegram."""
    token = os.getenv('TELEGRAM_BOT_TOKEN', '').strip()
    if not token:
        tg_log('Telegram is off: TELEGRAM_BOT_TOKEN is empty in .env')
        return
    try:
        data = requests.get(f'https://api.telegram.org/bot{token}/getMe', timeout=10).json()
        if data.get('ok'):
            tg_log('Telegram token OK, bot is @' + data['result'].get('username', '?'))
        else:
            tg_log('Telegram rejected the token:', data.get('description'), '- copy it again from @BotFather')
    except (requests.RequestException, ValueError) as exc:
        tg_log('Telegram not reachable:', exc)


def find_chat_ids(token):
    """Chat IDs of everyone who pressed Start on (or messaged) the bot. Remembered in CHATS_FILE,
    because Telegram only keeps those messages for about a day."""
    known = set()
    if os.path.exists(CHATS_FILE):
        known = {line.strip() for line in open(CHATS_FILE) if line.strip()}
    try:
        data = requests.get(f'https://api.telegram.org/bot{token}/getUpdates', timeout=10).json()
        if not data.get('ok'):
            tg_log('Telegram could not list who pressed Start:', data.get('description'))
        for update in data.get('result', []):
            msg = update.get('message') or update.get('my_chat_member') or {}
            chat = msg.get('chat') or {}
            if 'id' in chat:
                known.add(str(chat['id']))
    except (requests.RequestException, ValueError) as exc:
        tg_log('Telegram not reachable:', exc)
    if known:
        with open(CHATS_FILE, 'w') as f:
            f.write('\n'.join(sorted(known)) + '\n')
    return sorted(known)


def send_telegram(text):
    """Send text to Telegram. Needs only TELEGRAM_BOT_TOKEN in .env: messages go to everyone who
    pressed Start on the bot. TELEGRAM_CHAT_IDS is optional, to name the chats yourself."""
    token = os.getenv('TELEGRAM_BOT_TOKEN', '').strip()
    if not token:
        tg_log('Telegram is off: add TELEGRAM_BOT_TOKEN to .env')
        return
    chat_ids = [c.strip() for c in os.getenv('TELEGRAM_CHAT_IDS', '').split(',') if c.strip()]
    if not chat_ids:
        chat_ids = find_chat_ids(token)
    if not chat_ids:
        tg_log('Telegram: nobody has pressed Start on your bot yet. Open the bot in Telegram, press Start, then try again.')
        return
    for chat_id in chat_ids:
        try:
            r = requests.post(f'https://api.telegram.org/bot{token}/sendMessage',
                              json={'chat_id': chat_id, 'text': text}, timeout=10)
            if r.ok:
                tg_log('Telegram message sent to chat', chat_id)
            else:
                tg_log('Telegram error for chat', chat_id, ':', r.text)
        except requests.RequestException as exc:
            tg_log('Telegram not reachable:', exc)


# ---------------------------------------------------------------- database
def is_hashed(password):
    return password.startswith(('scrypt:', 'pbkdf2:'))


def init_db():
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    cursor.execute("CREATE TABLE IF NOT EXISTS user(name TEXT, password TEXT, mobile TEXT, email TEXT)")
    # Hash any password that is still stored as plain text (users from the original version)
    for rowid, password in cursor.execute("SELECT rowid, password FROM user").fetchall():
        if password and not is_hashed(password):
            cursor.execute("UPDATE user SET password = ? WHERE rowid = ?", (generate_password_hash(password), rowid))
    connection.commit()
    connection.close()


init_db()
check_telegram()

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.getenv('FLASK_SECRET_KEY', '').strip(),
    MAX_CONTENT_LENGTH=MAX_UPLOAD_MB * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=os.getenv('SESSION_COOKIE_SECURE') == '1',  # set to 1 when served over HTTPS
)
if app.config['SECRET_KEY'] in ('', 'change-me-to-a-long-random-string'):
    app.config['SECRET_KEY'] = secrets.token_hex(32)
    print('FLASK_SECRET_KEY is not set in .env, so everyone is signed out when the app restarts.')


def login_required(page):
    @wraps(page)
    def wrapper(*args, **kwargs):
        if 'user' not in session:
            return render_template('index.html', msg='Please log in first')
        return page(*args, **kwargs)
    return wrapper


@app.errorhandler(413)
def too_large(_error):
    return render_template('userlog.html', msg=f'That file is larger than {MAX_UPLOAD_MB} MB'), 413


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/userlog', methods=['GET', 'POST'])
def userlog():
    if request.method == 'POST':

        connection = sqlite3.connect(DB_PATH)
        cursor = connection.cursor()

        name = request.form['name']
        password = request.form['password']

        cursor.execute("SELECT password FROM user WHERE name = ?", (name,))
        result = cursor.fetchall()
        connection.close()

        if not any(check_password_hash(stored, password) for (stored,) in result):
            return render_template('index.html', msg='Sorry, Incorrect Credentials Provided,  Try Again')
        session.clear()
        session['user'] = name
        return render_template('userlog.html')

    return render_template('index.html')


@app.route('/userreg', methods=['GET', 'POST'])
def userreg():
    if request.method == 'POST':

        name = request.form['name'].strip()
        password = request.form['password']
        mobile = request.form['phone']
        email = request.form['email']

        if not name or len(password) < 8:
            return render_template('index.html', msg='Enter a username and a password of at least 8 characters')

        connection = sqlite3.connect(DB_PATH)
        cursor = connection.cursor()
        if cursor.execute("SELECT 1 FROM user WHERE name = ?", (name,)).fetchone():
            connection.close()
            return render_template('index.html', msg='That username is already taken')

        cursor.execute("INSERT INTO user VALUES (?, ?, ?, ?)",
                       (name, generate_password_hash(password), mobile, email))
        connection.commit()
        connection.close()

        return render_template('index.html', msg='Successfully Registered')

    return render_template('index.html')


@app.route('/userlog.html', methods=['GET'])
@login_required
def indexBt():
    return render_template('userlog.html')


@app.route('/graph.html', methods=['GET'])
@login_required
def graph():
    graphs = [('Accuracy', url_for('static', filename='accuracy_plot.png')),
              ('Loss', url_for('static', filename='loss_plot.png'))]
    return render_template('graph.html', graphs=graphs)


def read_image(data):
    """The uploaded bytes as an OpenCV image, or None when they are not a usable picture."""
    try:
        with Image.open(io.BytesIO(data)) as picture:
            width, height = picture.size
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    if width * height > MAX_PIXELS:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def new_upload_folder():
    """A fresh folder for this upload. The same person's previous one is removed."""
    previous = session.pop('upload', None)
    if previous:
        shutil.rmtree(os.path.join(UPLOAD_DIR, previous), ignore_errors=True)
    upload_id = secrets.token_hex(16)
    os.makedirs(os.path.join(UPLOAD_DIR, upload_id))
    session['upload'] = upload_id
    return upload_id


@app.route('/uploads/<upload_id>/<name>')
@login_required
def uploaded(upload_id, name):
    if upload_id != session.get('upload'):
        abort(404)
    return send_from_directory(os.path.join(BASE_DIR, UPLOAD_DIR, upload_id), name)


@app.route('/image', methods=['GET', 'POST'])
@login_required
def image():
    if request.method == 'POST':

        file = request.files.get('filename')
        image = read_image(file.read()) if file else None
        if image is None:
            return render_template('userlog.html', msg='Please choose a JPG or PNG image')
        if not classifier.ready:
            return render_template('userlog.html', msg='The trained model is missing. Put ResNet50_model.h5 in the '
                                                       'models folder (see models/README.md)')

        upload_id = new_upload_folder()
        folder = os.path.join(UPLOAD_DIR, upload_id)
        selected = os.path.join(folder, 'selected.png')  # PNG, so the model sees the exact pixels
        cv2.imwrite(selected, image)
        # #color conversion
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(os.path.join(folder, 'gray.jpg'), gray_image)
        # #apply the Canny edge detection
        edges = cv2.Canny(image, 250, 254)
        cv2.imwrite(os.path.join(folder, 'edges.jpg'), edges)
        # #apply thresholding to segment the image
        retval2, threshold2 = cv2.threshold(gray_image, 128, 255, cv2.THRESH_BINARY)
        cv2.imwrite(os.path.join(folder, 'threshold.jpg'), threshold2)
        # # create the sharpening kernel
        kernel_sharpening = np.array([[-1, -1, -1],
                                      [-1, 9, -1],
                                      [-1, -1, -1]])

        # # apply the sharpening kernel to the image
        sharpened = cv2.filter2D(image, -1, kernel_sharpening)

        # save the sharpened image
        cv2.imwrite(os.path.join(folder, 'sharpened.jpg'), sharpened)

        predicted_class, accuracy = predict_image(selected)

        str_label = ""
        Tre = ""
        Tre1 = ""
        if predicted_class == "benign":
            str_label = "benign"
            Tre = "Medical Treatment:"
            Tre1 = ["Surgical Excision: Complete removal to prevent complications or for cosmetic reasons.",
                    "Cryotherapy: Freezing the lesion with liquid nitrogen.",
                    "Topical Medications: Application of creams like imiquimod or fluorouracil for small lesions."]

        elif predicted_class == "malignant":
            str_label = "malignant"
            Tre = "Medical Treatment:"
            Tre1 = ["Surgery: Wide local excision or Mohs surgery to remove cancerous tissue.",
                    "Radiation Therapy: Used for inoperable cases or as adjuvant therapy.",
                    "Targeted Therapy/Immunotherapy: Drugs like pembrolizumab or nivolumab ."]

        send_telegram(predicted_class + ' ' + 'detected')
        send_telegram(str(Tre1))

        def view(name):
            return url_for('uploaded', upload_id=upload_id, name=name)

        return render_template('results.html', status=str_label, status2=f'{accuracy}', Treatment=Tre, Treatment1=Tre1,
                               ImageDisplay=view('selected.png'),
                               ImageDisplay1=view('gray.jpg'),
                               ImageDisplay2=view('edges.jpg'),
                               ImageDisplay3=view('threshold.jpg'),
                               ImageDisplay4=view('sharpened.jpg'))
    return render_template('userlog.html')


@app.route('/logout')
def logout():
    previous = session.get('upload')
    if previous:
        shutil.rmtree(os.path.join(UPLOAD_DIR, previous), ignore_errors=True)
    session.clear()
    return redirect(url_for('home'))


if __name__ == "__main__":
    # FLASK_DEBUG=1 shows error details in the browser. Never use it on a server others can reach.
    app.run(debug=os.getenv('FLASK_DEBUG') == '1', use_reloader=False)
