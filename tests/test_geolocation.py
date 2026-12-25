"""Exercise the location method without starting the GUI or loading a model."""
import ast
import pathlib
import re
import subprocess
import unittest
from types import SimpleNamespace
from typing import Optional, Tuple
from unittest.mock import Mock

class GeolocationTest(unittest.TestCase):
    def test_geolocation_uses_header_without_key_in_url(self):
        tree = ast.parse((pathlib.Path(__file__).resolve().parents[1] / "main.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PotholeDetection")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_wifi_location")
        post = Mock()
        post.return_value.json.return_value = {"location": {"lat": 1.25, "lng": 2.5}}
        stub = SimpleNamespace(google_api_key="test-key", logger=Mock())
        namespace = dict(Tuple=Tuple, Optional=Optional,
                         platform=SimpleNamespace(system=lambda: "Linux"),
                         subprocess=SimpleNamespace(check_output=lambda *a, **k: b"00:11:22:33:44:55", DEVNULL=subprocess.DEVNULL,
                             TimeoutExpired=subprocess.TimeoutExpired, CalledProcessError=subprocess.CalledProcessError),
                         re=re, requests=SimpleNamespace(post=post, RequestException=Exception))
        exec(compile(ast.Module(body=[method], type_ignores=[]), "main.py", "exec"), namespace)
        self.assertEqual(namespace["get_wifi_location"](stub), (1.25, 2.5))
        post.assert_called_once_with("https://www.googleapis.com/geolocation/v1/geolocate",
                                     headers={"X-Goog-Api-Key": "test-key"}, json={"wifiAccessPoints": [{"macAddress": "00:11:22:33:44:55"}]}, timeout=5)

if __name__ == "__main__":
    unittest.main()
