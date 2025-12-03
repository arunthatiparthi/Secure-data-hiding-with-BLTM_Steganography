from flask import Flask, render_template, request, redirect, url_for, jsonify
import os
import uuid
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
import itertools

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["RESULT_FOLDER"] = "static/results"

# make sure folders exist
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["RESULT_FOLDER"], exist_ok=True)

# --- Helpers ---

def text_to_bits(text):
    data = text.encode("utf-8")
    bits = []
    for byte in data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return bits

def bits_to_text(bits):
    n = len(bits) - (len(bits) % 8)
    bits = bits[:n]
    out = bytearray()
    for i in range(0, n, 8):
        val = 0
        for bit in bits[i:i+8]:
            val = (val << 1) | int(bit)
        out.append(val)
    return out.decode("utf-8", errors="ignore")

def int_to_bits(value, width):
    return [(value >> i) & 1 for i in range(width - 1, -1, -1)]

def bits_to_int(bits):
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v

# Chaotic Key Gen
def generate_logistic_key(num_bits, x0=0.7, r=3.99):
    x = x0
    key = []
    for _ in range(num_bits):
        x = r * x * (1 - x)
        key.append(1 if x > 0.5 else 0)
    return key

def xor_bits(a, b):
    return [x ^ y for x, y in zip(a, b)]

# Matrices
A3 = np.array([
    [1, 0, 0],
    [1, 1, 0],
    [1, 1, 1]
], dtype=int)

A4 = np.array([
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [1, 1, 1, 0],
    [1, 1, 1, 1]
], dtype=int)

def hamming_weight(v_bits):
    return sum(v_bits)

def build_standard_array(A):
    k = A.shape[0]
    mapping = {}
    for v in itertools.product([0, 1], repeat=k):
        v_vec = np.array(v, dtype=int).reshape(k, 1)
        delta = (A.dot(v_vec) % 2).flatten().tolist()
        key = tuple(delta)
        if key not in mapping or hamming_weight(v) < hamming_weight(mapping[key]):
            mapping[key] = list(v)
    return mapping

STANDARD_A3 = build_standard_array(A3)
STANDARD_A4 = build_standard_array(A4)

# Pixel mapping functions
def get_cover_bits_3(R, G, B):
    return [R & 1, G & 1, B & 1]

def put_stego_bits_3(R, G, B, vs):
    R = (int(R) & 0xFE) | vs[0]
    G = (int(G) & 0xFE) | vs[1]
    B = (int(B) & 0xFE) | vs[2]
    return R, G, B

def get_cover_bits_4(R, G, B):
    # 1-2-1 bits
    r0 = R & 1
    g0 = G & 1
    g1 = (G >> 1) & 1
    b0 = B & 1
    return [r0, g0, g1, b0]

def put_stego_bits_4(R, G, B, vs):
    R = int(R)
    G = int(G)
    B = int(B)
    R = (R & 0xFE) | vs[0]
    G = (G & 0xFC) | (vs[1] << 0) | (vs[2] << 1)
    B = (B & 0xFE) | vs[3]
    return R, G, B

# Core Logic
def embed_bits_in_image(arr, bits, matrix_size):
    arr = arr.copy()
    h, w, _ = arr.shape

    if matrix_size == 3:
        A = A3
        std_map = STANDARD_A3
        get_cover = get_cover_bits_3
        put_stego = put_stego_bits_3
    elif matrix_size == 4:
        A = A4
        std_map = STANDARD_A4
        get_cover = get_cover_bits_4
        put_stego = put_stego_bits_4
    else:
        raise ValueError("Invalid matrix size")

    k = matrix_size
    total_cap = h * w * k
    if len(bits) > total_cap:
        raise ValueError(f"Message too big")

    bit_idx = 0
    for i in range(h):
        for j in range(w):
            if bit_idx >= len(bits):
                return arr

            R, G, B = arr[i, j]
            vc = get_cover(int(R), int(G), int(B))
            v_col = np.array(vc, dtype=int).reshape(k, 1)
            z = (A.dot(v_col) % 2).flatten().tolist()

            m_bits = bits[bit_idx:bit_idx + k]
            if len(m_bits) < k:
                m_bits += [0] * (k - len(m_bits))

            delta_bits = [z[t] ^ m_bits[t] for t in range(k)]
            Vn = std_map[tuple(delta_bits)]
            vs = [vc[t] ^ Vn[t] for t in range(k)]

            R2, G2, B2 = put_stego(R, G, B, vs)
            arr[i, j] = [R2, G2, B2]

            bit_idx += k

    return arr

def extract_cipher_bits_from_image(arr, matrix_size):
    h, w, _ = arr.shape
    bits = []

    if matrix_size == 3:
        A = A3
        get_cover = get_cover_bits_3
    elif matrix_size == 4:
        A = A4
        get_cover = get_cover_bits_4
    else:
        raise ValueError("Invalid matrix size")

    k = matrix_size

    for i in range(h):
        for j in range(w):
            R, G, B = arr[i, j]
            vs = get_cover(int(R), int(G), int(B))
            v_col = np.array(vs, dtype=int).reshape(k, 1)
            m_bits = (A.dot(v_col) % 2).flatten().tolist()
            bits.extend(m_bits)

    return bits

def embed_message_image(cover_img, message, matrix_size, x0=0.7, r=3.99):
    arr = np.array(cover_img.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    k = matrix_size
    
    msg_bits = text_to_bits(message)
    msg_len = len(message.encode("utf-8"))

    header_bits = int_to_bits(msg_len, 32)
    plain_bits = header_bits + msg_bits

    pad = (k - (len(plain_bits) % k)) % k
    plain_bits += [0] * pad

    capacity = h * w * k
    if len(plain_bits) > capacity:
        raise ValueError("Message too big")

    key_bits = generate_logistic_key(len(plain_bits), x0=x0, r=r)
    cipher_bits = xor_bits(plain_bits, key_bits)

    stego_arr = embed_bits_in_image(arr, cipher_bits, matrix_size)
    return arr, stego_arr, capacity, len(plain_bits), msg_len

def extract_message_image(stego_img, matrix_size, x0=0.7, r=3.99):
    arr = np.array(stego_img.convert("RGB"), dtype=np.uint8)
    cipher_bits = extract_cipher_bits_from_image(arr, matrix_size)
    key_bits = generate_logistic_key(len(cipher_bits), x0=x0, r=r)
    plain_bits = xor_bits(cipher_bits, key_bits)

    msg_len = bits_to_int(plain_bits[:32])
    total_bits = msg_len * 8

    if 32 + total_bits > len(plain_bits):
        raise ValueError("Cannot extract message")

    msg_bits = plain_bits[32:32 + total_bits]
    return bits_to_text(msg_bits)

# Metrics
def compute_metrics(orig_arr, stego_arr):
    orig = orig_arr.astype(np.float64)
    stego = stego_arr.astype(np.float64)

    mse = np.mean((orig - stego) ** 2)
    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10 * np.log10((255.0 ** 2) / mse)

    # SSIM
    ssim_val = ssim(orig_arr, stego_arr, channel_axis=2)

    # Correlation
    o_flat = orig.flatten()
    s_flat = stego.flatten()
    cc = float(np.corrcoef(o_flat, s_flat)[0, 1])

    # Image Fidelity
    num = np.sum((orig - stego) ** 2)
    den = np.sum(orig ** 2) + 1e-12
    if_val = 1.0 - (num / den)

    return {
        "MSE": float(mse),
        "PSNR": float(psnr),
        "SSIM": float(ssim_val),
        "CC": cc,
        "IF": float(if_val),
    }

# Routes
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/embed", methods=["POST"])
def embed_route():
    file = request.files.get("cover_image")
    secret_text = request.form.get("secret_text", "").strip()
    matrix_size = int(request.form.get("matrix_size", "3"))

    if not file or secret_text == "":
        error_msg = "Please select an image and enter a message."
        if request.headers.get('Accept') == 'application/json':
            return jsonify({"error": error_msg}), 400
        return render_template("index.html", embed_error=error_msg)

    # Load image from upload
    try:
        cover_img = Image.open(file.stream)
    except Exception as e:
        error_msg = f"Cannot open image: {e}"
        if request.headers.get('Accept') == 'application/json':
            return jsonify({"error": error_msg}), 400
        return render_template("index.html", embed_error=error_msg)

    try:
        orig_arr, stego_arr, capacity_bits, used_bits, msg_bytes = embed_message_image(
            cover_img, secret_text, matrix_size=matrix_size
        )
    except Exception as e:
        error_msg = str(e)
        if request.headers.get('Accept') == 'application/json':
            return jsonify({"error": error_msg}), 400
        return render_template("index.html", embed_error=error_msg)

    # Save stego image
    stego_filename = f"stego_{uuid.uuid4().hex}.png"
    stego_path = os.path.join(app.config["RESULT_FOLDER"], stego_filename)
    stego_img = Image.fromarray(stego_arr.astype(np.uint8), "RGB")
    stego_img.save(stego_path)

    metrics = compute_metrics(orig_arr, stego_arr)
    h, w, _ = orig_arr.shape
    bpp = used_bits / (h * w)
    
    stego_url = url_for("static", filename=f"results/{stego_filename}")

    if request.headers.get('Accept') == 'application/json':
        return jsonify({
            "success": True,
            "stego_image_url": stego_url,
            "matrix_size": matrix_size,
            "capacity_bits": capacity_bits,
            "used_bits": used_bits,
            "bits_per_pixel": bpp,
            "msg_bytes": msg_bytes,
            "metrics": metrics
        })

    return render_template(
        "index.html",
        embed_success=True,
        stego_image_url=stego_url,
        matrix_size=matrix_size,
        capacity_bits=capacity_bits,
        used_bits=used_bits,
        bits_per_pixel=bpp,
        msg_bytes=msg_bytes,
        metrics=metrics,
    )

@app.route("/extract", methods=["POST"])
def extract_route():
    file = request.files.get("stego_image")
    matrix_size = int(request.form.get("matrix_size_extract", "3"))

    if not file:
        error_msg = "Please select a stego image."
        if request.headers.get('Accept') == 'application/json':
            return jsonify({"error": error_msg}), 400
        return render_template("index.html", extract_error=error_msg)

    try:
        stego_img = Image.open(file.stream)
    except Exception as e:
        error_msg = f"Cannot open image: {e}"
        if request.headers.get('Accept') == 'application/json':
            return jsonify({"error": error_msg}), 400
        return render_template("index.html", extract_error=error_msg)

    try:
        message = extract_message_image(stego_img, matrix_size=matrix_size)
    except Exception as e:
        error_msg = str(e)
        if request.headers.get('Accept') == 'application/json':
            return jsonify({"error": error_msg}), 400
        return render_template("index.html", extract_error=error_msg)

    if request.headers.get('Accept') == 'application/json':
        return jsonify({
            "success": True,
            "extracted_message": message,
            "matrix_size_extract": matrix_size
        })

    return render_template("index.html", extracted_message=message, matrix_size_extract=matrix_size)

if __name__ == "__main__":
    # Run on localhost
    app.run(host="0.0.0.0", port=5000, debug=True)
