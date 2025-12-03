import numpy as np
from algorithm import embed_bits_in_image, extract_cipher_bits_from_image

def test_a4():
    try:
        # Create 1 pixel image
        arr = np.zeros((1, 1, 3), dtype=np.uint8)
        # R=100, G=100, B=100
        arr[0, 0] = [100, 100, 100]
        
        # Message bits: 1, 0, 1, 1
        msg_bits = [1, 0, 1, 1]
        
        # Embed
        stego_arr = embed_bits_in_image(arr, msg_bits, matrix_size=4)
        
        # Extract
        extracted_bits = extract_cipher_bits_from_image(stego_arr, matrix_size=4)
        
        with open("debug_result.txt", "w") as f:
            f.write(f"Original: {msg_bits}\n")
            f.write(f"Extracted: {extracted_bits}\n")
            if msg_bits == extracted_bits:
                f.write("SUCCESS\n")
            else:
                f.write("FAILURE\n")
                
    except Exception as e:
        with open("debug_result.txt", "w") as f:
            f.write(f"ERROR: {e}\n")

if __name__ == "__main__":
    test_a4()
