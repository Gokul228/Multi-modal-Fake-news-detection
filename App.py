import os

# xception.h5 is usually saved with older Keras; Keras 3 rejects legacy SeparableConv2D configs unless this is set before TensorFlow is imported.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

from flask import Flask, flash, redirect, render_template, request, session, url_for
from werkzeug.utils import secure_filename
import mysql.connector
import numpy as np

import config

UPLOAD_DIR = config.UPLOAD_DIR
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

import db_setup

db_setup.ensure_mysql_ready()

app = Flask(__name__, static_folder=str(config.STATIC_DIR), static_url_path="/static")
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "789546321452145a")

_text_model = None
_tokenizer = None
_device = None


def get_mysql_connection():
    return mysql.connector.connect(
        user=config.MYSQL_USER,
        password=config.MYSQL_PASSWORD,
        host=config.MYSQL_HOST,
        database=config.MYSQL_DATABASE,
        charset=config.MYSQL_CHARSET,
        use_unicode=True,
    )


def _save_upload(file_storage):
    name = secure_filename(file_storage.filename or "") or "upload.bin"
    path = UPLOAD_DIR / name
    file_storage.save(str(path))
    return name


def ensure_text_model():
    """Load DistilBERT once; allows browsing the site without model.pt until you run text predict."""
    global _text_model, _tokenizer, _device
    if _text_model is not None:
        return
    import torch
    from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

    if not os.path.isfile(config.MODEL_PATH):
        raise FileNotFoundError(
            "Missing weights file: %s — copy model.pt here or set MODEL_PATH in .env"
            % config.MODEL_PATH
        )

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device %s for text model." % _device)

    _tokenizer = DistilBertTokenizer.from_pretrained(config.BERT_MODEL_NAME, do_lower_case=True)
    _text_model = DistilBertForSequenceClassification.from_pretrained(config.BERT_MODEL_NAME)
    try:
        state = torch.load(config.MODEL_PATH, map_location=_device, weights_only=False)
    except TypeError:
        state = torch.load(config.MODEL_PATH, map_location=_device)
    _text_model.load_state_dict(state)
    _text_model.to(_device)
    _text_model.eval()


def process_data(df, out, tokenizer, max_len=None):
    import torch

    if max_len is None:
        max_len = config.TEXT_MAX_LEN
    enc = tokenizer(
        df,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids_train = enc["input_ids"]
    attention_mask_train = enc["attention_mask"]
    output_train = torch.tensor(out)
    return input_ids_train, attention_mask_train, output_train


def run_text_prediction(raw_text):
    """
    Returns dict: res ('Fake'|'True'|'Uncertain'), prediction (argmax class),
    p_fake / p_real (percent 0-100), confidence (max prob percent).
    Class 0 = Fake, 1 = Real (matches current app mapping).
    """
    import torch
    import torch.nn.functional as F

    ensure_text_model()
    text = " ".join((raw_text or "").split())
    if not text:
        return {
            "res": "Uncertain",
            "prediction": -1,
            "p_fake": 0.0,
            "p_real": 0.0,
            "confidence": 0.0,
        }

    input_ids, attn, _ = process_data(text, 0, _tokenizer)
    input_ids = input_ids.to(_device)
    attn = attn.to(_device)
    with torch.no_grad():
        logits = _text_model(input_ids, attn).logits
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]

    pred = int(np.argmax(probs))
    max_p = float(np.max(probs))
    nclass = probs.shape[0]
    if nclass >= 2:
        p_fake = float(probs[0]) * 100.0
        p_real = float(probs[1]) * 100.0
    else:
        p_fake = float(probs[0]) * 100.0
        p_real = 100.0 - p_fake

    thr = config.TEXT_CONFIDENCE_THRESHOLD
    if max_p < thr:
        label = "Uncertain"
    elif pred == 0:
        label = "Fake"
    else:
        label = "True"

    return {
        "res": label,
        "prediction": pred,
        "p_fake": round(p_fake, 1),
        "p_real": round(p_real, 1),
        "confidence": round(max_p * 100.0, 1),
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/AdminLogin")
def AdminLogin():
    return render_template("AdminLogin.html")


@app.route("/adminlogin", methods=["GET", "POST"])
def adminlogin():
    if request.method == "POST":
        u = (request.form.get("uname") or "").strip()
        p = (request.form.get("pas") or "").strip()
        if u.lower() == config.ADMIN_USERNAME.lower() and p == config.ADMIN_PASSWORD:
            try:
                conn = get_mysql_connection()
                cur = conn.cursor()
                cur.execute("SELECT * FROM regtb ")
                data = cur.fetchall()
                conn.close()
                return render_template("AdminHome.html", data=data)
            except mysql.connector.Error as err:
                flash("Could not load users: %s" % err)
                return render_template("AdminLogin.html")
        flash("Username or Password is wrong")
    return render_template("AdminLogin.html")


@app.route("/AdminHome")
def AdminHome():
    conn = get_mysql_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM regtb ")
    data = cur.fetchall()
    conn.close()
    return render_template("AdminHome.html", data=data)


@app.route("/NewUser")
def NewUser():
    return render_template("NewUser.html")


@app.route("/newuser", methods=["GET", "POST"])
def newuser():
    if request.method == "POST":
        name = request.form["name"]
        age = request.form["age"]
        gender = request.form["gender"]
        mobile = request.form["mobile"]
        email = request.form["email"]
        district = (request.form.get("district") or "").strip()
        uname = request.form["uname"]
        pas = request.form["pas"]
        file = request.files.get("file")
        if file and file.filename and file.filename.strip():
            fname = _save_upload(file)
        else:
            fname = ""

        conn = get_mysql_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO regtb (Name, Age, Gender, Mobile, Email, Address, Profile, UserName, Password) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (name, age, gender, mobile, email, district, fname, uname, pas),
        )
        conn.commit()
        conn.close()
        flash("New User register successfully")
        conn = get_mysql_connection()
        cur = conn.cursor()
        cur.execute("SELECT * FROM regtb ")
        data = cur.fetchall()
        conn.close()
        return render_template("UserLogin.html", data=data)
    return render_template("NewUser.html")


@app.route("/UserLogin")
def UserLogin():
    return render_template("UserLogin.html")


@app.route("/userlogin", methods=["GET", "POST"])
def userlogin():
    if request.method == "POST":
        uname = request.form["uname"]
        pas = request.form["pas"]
        session["uname"] = uname

        conn = get_mysql_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * from regtb where UserName=%s and password=%s",
            (uname, pas),
        )
        data = cursor.fetchone()
        conn.close()
        if data is None:
            flash("UserName or Password is wrong...!")
            return render_template("UserLogin.html")

        conn = get_mysql_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM regtb where UserName=%s and password=%s",
            (uname, pas),
        )
        data = cur.fetchall()
        conn.close()
        flash("Your are Logged In...!")
        return render_template("UserHome.html", data=data)
    return render_template("UserLogin.html")


@app.route("/UserHome")
def UserHome():
    if not session.get("uname"):
        flash("Please sign in first.")
        return redirect(url_for("UserLogin"))
    uname = session["uname"]
    conn = get_mysql_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM regtb where UserName=%s ", (uname,))
    data = cur.fetchall()
    conn.close()
    return render_template("UserHome.html", data=data)


@app.route("/logout")
def logout():
    session.pop("uname", None)
    flash("You have been logged out.")
    return redirect(url_for("home"))


@app.route("/Predict")
def Predict():
    return render_template("Predict.html")


@app.route("/ImPredict")
def ImPredict():
    return render_template("ImPredict.html")


@app.route("/Upload")
def Upload():
    return render_template("Uploadtxt.html")


@app.route("/predict", methods=["POST"])
def predict():
    if request.method != "POST":
        return redirect(url_for("Predict"))
    try:
        comment = request.form["news"]
        r = run_text_prediction(comment)
    except FileNotFoundError as e:
        flash(str(e))
        return redirect(url_for("Predict"))
    return render_template(
        "Result.html",
        prediction=r["prediction"],
        res=r["res"],
        p_fake=r["p_fake"],
        p_real=r["p_real"],
        confidence=r["confidence"],
    )


@app.route("/predict1", methods=["POST"])
def predict1():
    if request.method != "POST":
        return redirect(url_for("Upload"))
    file = request.files["file"]
    fname = _save_upload(file)
    try:
        with open(UPLOAD_DIR / fname, "r", encoding="latin-1") as f:
            content = f.read()
        r = run_text_prediction(content)
    except FileNotFoundError as e:
        flash(str(e))
        return redirect(url_for("Upload"))
    return render_template(
        "Result.html",
        prediction=r["prediction"],
        res=r["res"],
        p_fake=r["p_fake"],
        p_real=r["p_real"],
        confidence=r["confidence"],
    )


def load_keras_image_model(path: str):
    """Load .h5 from older Keras/TF. Keras 3 rejects legacy SeparableConv2D configs; tf_keras fallback loads many old .h5 files."""
    import tensorflow as tf

    try:
        try:
            return tf.keras.models.load_model(path, compile=False, safe_mode=False)
        except TypeError:
            return tf.keras.models.load_model(path, compile=False)
    except Exception as first_err:
        try:
            import tf_keras

            return tf_keras.models.load_model(path, compile=False)
        except ImportError:
            raise first_err


@app.route("/impredict1", methods=["POST"])
def impredict1():
    if request.method != "POST":
        return redirect(url_for("ImPredict"))

    if not os.path.isfile(config.IMAGE_MODEL_PATH):
        flash("Missing image weights: %s" % config.IMAGE_MODEL_PATH)
        return redirect(url_for("ImPredict"))

    file = request.files["file"]
    fname = _save_upload(file)

    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        flash("Install Pillow for image prediction: pip install Pillow")
        return redirect(url_for("ImPredict"))

    from tensorflow.keras.applications.xception import preprocess_input
    from tensorflow.keras.preprocessing import image

    try:
        model = load_keras_image_model(config.IMAGE_MODEL_PATH)
    except Exception as err:
        flash(
            "Could not load xception.h5 (Keras/TF mismatch). Try: pip install tf-keras  OR  tensorflow==2.15.0. Error: %s"
            % (str(err)[:280],)
        )
        return redirect(url_for("ImPredict"))
    # Index 0 / 1 reversed vs ["fake","real"]: same logits, swapped labels
    class_names = ["real", "fake"]
    img_width, img_height = 299, 299

    img_path = str(UPLOAD_DIR / fname)
    img = image.load_img(img_path, target_size=(img_width, img_height))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    pred = model.predict(img_array)
    pred_class = int(np.argmax(pred))
    confidence = round(float(np.max(pred)) * 100, 2)

    return render_template(
        "Result1.html",
        prediction=class_names[pred_class],
        res=confidence,
        img=fname,
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=True)
