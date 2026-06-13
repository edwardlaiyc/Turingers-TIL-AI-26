"""Passthrough noising baseline.

The private competition repo treated this track as lower priority than AE, ASR,
CV, NLP, and finals integration. The public showcase keeps a valid endpoint that
preserves the input image and documents the service contract.
"""

import base64


class NoiseManager:

    def __init__(self):
        pass

    def noise(self, image: bytes) -> str:
        """Return the original image bytes encoded as base64.

        Args:
            image: The image file in bytes.

        Returns:
            A base64 string satisfying the noising service contract.
        """
        return base64.b64encode(image).decode("ascii")
