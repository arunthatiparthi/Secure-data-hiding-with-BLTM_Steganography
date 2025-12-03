import unittest
import numpy as np
from PIL import Image
from algorithm import embed_message_image, extract_message_image
import traceback

class TestStego(unittest.TestCase):
    
    def setUp(self):
        # make a random image (100x100)
        self.width = 100
        self.height = 100
        # random pixels
        self.arr = np.random.randint(0, 256, (self.height, self.width, 3), dtype=np.uint8)
        self.img = Image.fromarray(self.arr)
        
        self.message = "Hello, World! This is a test message."

    def test_matrix_3(self):
        print("Testing A3...")
        try:
            k = 3
            _, stego_arr, _, _, _ = embed_message_image(self.img, self.message, matrix_size=k)
            stego_img = Image.fromarray(stego_arr)
            extracted = extract_message_image(stego_img, matrix_size=k)
            self.assertEqual(self.message, extracted)
            print("A3 PASS")
        except Exception:
            traceback.print_exc()
            self.fail("A3 Failed")

    def test_matrix_4(self):
        print("Testing A4...")
        try:
            k = 4
            _, stego_arr, _, _, _ = embed_message_image(self.img, self.message, matrix_size=k)
            stego_img = Image.fromarray(stego_arr)
            extracted = extract_message_image(stego_img, matrix_size=k)
            self.assertEqual(self.message, extracted)
            print("A4 PASS")
        except Exception:
            traceback.print_exc()
            self.fail("A4 Failed")

if __name__ == '__main__':
    unittest.main()
