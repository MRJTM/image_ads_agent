"""Hide the GPU image's dist-packages when we borrow the image's python3.11.

The GPU container ships transformers/peft/torch in an unknown version, and its
dist-packages also carries C extensions compiled against a different NumPy or
OpenSSL than the venv we put on PYTHONPATH.  The mixed import graph then dies in
places far from the real cause (e.g. ``transformers.audio_utils -> soxr`` with
``numpy.core.multiarray failed to import``, or accelerate -> boto3 -> OpenSSL).

``site`` imports this module after processing .pth files, so dropping the image
directories here keeps venv .pth side effects (cuda bindings redirector,
cutlass dsl paths) while making the image's packages invisible.  Everything the
run needs comes from the venv site-packages already on PYTHONPATH.
"""
import sys

sys.path[:] = [p for p in sys.path if not p.endswith("dist-packages")]