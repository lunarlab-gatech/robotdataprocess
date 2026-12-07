import os
from pathlib import Path
from pyproj.exceptions import ProjError
from typing import List
import unittest
import urllib.request

def pdf_font_types(pdf_path: Path) -> List[str]:
    """Font type (e.g. ``Type1``, ``Type3``, ``TrueType``) of every font embedded in a PDF's first page."""
    import fitz  # Imported here: as the module's first import it loads an old libstdc++ that breaks later imports
    with fitz.open(str(pdf_path)) as doc:
        return [font[2] for font in doc[0].get_fonts(full=True)]

def skip_if_proj_grid_offline(test_case: unittest.TestCase, error: ProjError) -> None:
    """ Skips ``test_case`` if ``error`` means a PROJ grid (e.g. EGM2008) is uncached and the network is unavailable. """
    if "Network error" in str(error):
        test_case.skipTest(f"PROJ grid not cached and network unavailable: {error}")

def safe_urlretrieve(url, dest_path):
    """
    A method that retrives a file from a url, making sure
    to create the destination path if it doesn't exist.

    Throws:
        RuntimeError - If the recieved content is html.
    """
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    with urllib.request.urlopen(url, timeout=10) as response:
        content_type = response.headers.get('Content-Type', '')
        if 'text/html' in content_type:
            raise RuntimeError(f"Failed to download {url}: received HTML instead of the expected file")
        with open(dest_path, 'wb') as out_file:
            while True:
                chunk = response.read(8192)
                if not chunk:
                    break
                out_file.write(chunk)