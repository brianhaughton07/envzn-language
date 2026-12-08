#!/usr/bin/env python3
"""A module-qualified location (`ENVZN:Array.ev`) resolves to the source file it names.

The compiler prints a kernel template's location as `ENVZN:<file>` and a dependency's as
`<module>:<file>`. Read as a path, go-to-definition opened `file://<cwd>/ENVZN:Array.ev`,
which does not exist. A location naming no existing file gives no location at all.

    python3 editors/tests/test_lsp_module_locations.py     # or: pytest
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "editors" / "lsp"))

import analysis    # noqa: E402


class TestModuleLocations(unittest.TestCase):
    def test_kernel_template_maps_to_kernel_src(self):
        uri = analysis.to_uri("ENVZN:Array.ev")
        self.assertEqual(uri, (ROOT / "kernel" / "src" / "Array.ev").resolve().as_uri())
        self.assertTrue((ROOT / "kernel" / "src" / "Array.ev").is_file())

    def test_dependency_maps_to_its_src(self):
        uri = analysis.to_uri("mda:Mda.ev")
        self.assertEqual(uri, (ROOT / "mda" / "src" / "Mda.ev").resolve().as_uri())

    def test_unknown_module_gives_no_location(self):
        self.assertIsNone(analysis.to_uri("NoSuchModule:Nothing.ev"))
        doc = {"declarations": [{"name": "Ghost", "file": "NoSuchModule:Ghost.ev",
                                 "position": {"line": 0, "character": 0}}]}
        self.assertEqual(analysis.definitions(doc, "Ghost"), [])

    def test_definition_on_a_kernel_template_opens_the_kernel_file(self):
        doc = {"declarations": [{"name": "Array", "file": "ENVZN:Array.ev",
                                 "position": {"line": 3, "character": 0}}]}
        hits = analysis.definitions(doc, "Array")
        self.assertEqual([h["uri"] for h in hits],
                         [(ROOT / "kernel" / "src" / "Array.ev").resolve().as_uri()])

    def test_paths_are_unchanged(self):
        self.assertEqual(analysis.to_uri("/tmp/x.ev"), Path("/tmp/x.ev").resolve().as_uri())
        self.assertFalse(analysis._MODULE_LOCATION.match("C:/work/x.ev"))


if __name__ == "__main__":
    unittest.main()
