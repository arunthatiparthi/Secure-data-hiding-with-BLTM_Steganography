import sys
import os

output_file = "setup_status.txt"

try:
    import flask
    import numpy
    import PIL
    import skimage
    with open(output_file, "w") as f:
        f.write("SUCCESS: Dependencies found.\n")
except ImportError as e:
    with open(output_file, "w") as f:
        f.write(f"FAILURE: {e}\n")

try:
    # Add current dir to path just in case
    sys.path.append(os.getcwd())
    from algorithm import embed_message_image
    with open(output_file, "a") as f:
        f.write("SUCCESS: Algorithm imported.\n")
except Exception as e:
    with open(output_file, "a") as f:
        f.write(f"FAILURE: Algorithm import error: {e}\n")
