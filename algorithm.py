import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
import itertools

# helper to turn string into list of bits
def text_to_bits(text):
    data = text.encode("utf-8")
    bits = []
    for byte in data:
        # get bits from each byte
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return bits

# turn list of bits back to string
def bits_to_text(bits):
    # make sure we have full bytes
    n = len(bits) - (len(bits) % 8)
    bits = bits[:n]
    
    out = bytearray()
    for i in range(0, n, 8):
        val = 0
        chunk = bits[i:i+8]
        for bit in chunk:
            val = (val << 1) | int(bit)
        out.append(val)
        
    return out.decode("utf-8", errors="ignore")

def int_to_bits(value, width):
    # convert int to binary list
    return [(value >> i) & 1 for i in range(width - 1, -1, -1)]

def bits_to_int(bits):
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v

# Logistic map for chaotic key generation
def generate_logistic_key(num_bits, x0=0.7, r=3.99):
    x = x0
    key = []
    for _ in range(num_bits):
        x = r * x * (1 - x)
        # threshold at 0.5
        if x > 0.5:
            key.append(1)
        else:
            key.append(0)
    return key

def xor_bits(a, b):
    return [x ^ y for x, y in zip(a, b)]

# BLTM matrices and their Inverses
A3 = np.array([
    [1, 0, 0],
    [1, 1, 0],
    [1, 1, 1]
], dtype=int)

INV_A3 = np.array([
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 1]
], dtype=int)

A4 = np.array([
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [1, 1, 1, 0],
    [1, 1, 1, 1]
], dtype=int)

INV_A4 = np.array([
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [0, 1, 1, 0],
    [0, 0, 1, 1]
], dtype=int)

# 3x3 pixel mapping
def get_cover_bits_3(R, G, B):
    return [R & 1, G & 1, B & 1]

def put_stego_bits_3(R, G, B, vs):
    # clear LSB and set new bit
    R = (int(R) & 0xFE) | vs[0]
    G = (int(G) & 0xFE) | vs[1]
    B = (int(B) & 0xFE) | vs[2]
    return R, G, B

# 4x4 pixel mapping (1-2-1)
def get_cover_bits_4(R, G, B):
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
    # G gets 2 bits
    G = (G & 0xFC) | (vs[1] << 0) | (vs[2] << 1)
    B = (B & 0xFE) | vs[3]
    return R, G, B

# Main embedding function
def embed_bits_in_image(arr, bits, matrix_size):
    arr = arr.copy()
    h, w, _ = arr.shape

    # setup based on matrix size
    if matrix_size == 3:
        INV_A = INV_A3
        put_stego = put_stego_bits_3
    elif matrix_size == 4:
        INV_A = INV_A4
        put_stego = put_stego_bits_4
    else:
        raise ValueError("Matrix size must be 3 or 4")

    k = matrix_size
    total_cap = h * w * k
    
    if len(bits) > total_cap:
        print(f"Warning: Message too big! Needed {len(bits)}, have {total_cap}")
        raise ValueError("Message too large")

    bit_idx = 0
    
    # loop over pixels
    for i in range(h):
        for j in range(w):
            if bit_idx >= len(bits):
                return arr

            R, G, B = arr[i, j]
            
            # get next chunk of message bits
            m_bits = bits[bit_idx : bit_idx + k]
            
            # padding if we run out
            if len(m_bits) < k:
                m_bits += [0] * (k - len(m_bits))

            # Calculate new bits directly using Inverse Matrix
            # v_new = INV_A * m
            m_vec = np.array(m_bits, dtype=int).reshape(k, 1)
            vs_vec = (INV_A.dot(m_vec) % 2).flatten().tolist()
            
            # put back into pixel
            R2, G2, B2 = put_stego(R, G, B, vs_vec)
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
        raise ValueError("Matrix size must be 3 or 4")

    k = matrix_size

    for i in range(h):
        for j in range(w):
            R, G, B = arr[i, j]
            
            # extract bits
            vs = get_cover(int(R), int(G), int(B))
            v_col = np.array(vs, dtype=int).reshape(k, 1)
            
            # multiply by matrix to get message bits
            m_bits = (A.dot(v_col) % 2).flatten().tolist()
            bits.extend(m_bits)

    return bits

# Wrapper to handle text message and keys
def embed_message_image(cover_img, message, matrix_size, x0=0.7, r=3.99):
    arr = np.array(cover_img.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    k = matrix_size
    
    msg_bits = text_to_bits(message)
    msg_len = len(message.encode("utf-8"))

    # add 32-bit header for length
    header_bits = int_to_bits(msg_len, 32)
    plain_bits = header_bits + msg_bits

    # pad to multiple of k
    pad = (k - (len(plain_bits) % k)) % k
    plain_bits += [0] * pad

    capacity = h * w * k
    if len(plain_bits) > capacity:
        raise ValueError("Message is too long for this image")

    # encrypt with chaotic key
    key_bits = generate_logistic_key(len(plain_bits), x0=x0, r=r)
    cipher_bits = xor_bits(plain_bits, key_bits)

    # do the embedding
    stego_arr = embed_bits_in_image(arr, cipher_bits, matrix_size)
    
    return arr, stego_arr, capacity, len(plain_bits), msg_len

def extract_message_image(stego_img, matrix_size, x0=0.7, r=3.99):
    arr = np.array(stego_img.convert("RGB"), dtype=np.uint8)
    
    # extract all bits
    cipher_bits = extract_cipher_bits_from_image(arr, matrix_size)
    
    # decrypt
    key_bits = generate_logistic_key(len(cipher_bits), x0=x0, r=r)
    plain_bits = xor_bits(cipher_bits, key_bits)

    # read header
    msg_len = bits_to_int(plain_bits[:32])
    total_bits = msg_len * 8

    if 32 + total_bits > len(plain_bits):
        raise ValueError("Extraction failed: invalid header")

    msg_bits = plain_bits[32 : 32 + total_bits]
    return bits_to_text(msg_bits)
