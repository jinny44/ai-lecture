import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import engine


class _Response(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class FetchAlphaFoldPdbTests(unittest.TestCase):
    def test_standalone_structure_generator_stops_before_screening(self):
        events = [
            {"type": "candidates"}, {"type": "stage", "id": 1},
            {"type": "console"}, {"type": "af_start"},
            {"type": "af_done"}, {"type": "log"},
            {"type": "stage", "id": 2}, {"type": "train"},
        ]
        with patch.object(engine, "run_pipeline", return_value=iter(events)) as pipeline:
            result = list(engine.run_alphafold("oncology", seed=3))

        self.assertEqual([event["type"] for event in result],
                         ["console", "af_start", "af_done", "log"])
        pipeline.assert_called_once_with("oncology", seed=3, pace=0)

    def test_uses_api_pdb_url_and_caches_under_its_versioned_name(self):
        pdb_url = "https://alphafold.ebi.ac.uk/files/AF-P00533-F1-model_v6.pdb"
        pdb_text = "HEADER\n" + ("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 90.00           C\n" * 20)
        responses = [
            _Response(json.dumps([{"pdbUrl": pdb_url}]).encode()),
            _Response(pdb_text.encode()),
        ]
        requested_urls = []

        def open_url(request, timeout):
            requested_urls.append(request.full_url)
            return responses.pop(0)

        with tempfile.TemporaryDirectory() as cache_dir:
            with patch.object(engine, "AF_CACHE", cache_dir), patch(
                "engine.urllib.request.urlopen", side_effect=open_url
            ):
                text, source = engine.fetch_alphafold_pdb("P00533")

            self.assertEqual(source, "download")
            self.assertEqual(text, pdb_text)
            self.assertEqual(
                requested_urls,
                ["https://alphafold.ebi.ac.uk/api/prediction/P00533", pdb_url],
            )
            self.assertTrue(os.path.isfile(os.path.join(cache_dir, "AF-P00533-F1-model_v6.pdb")))
            self.assertFalse(os.path.exists(os.path.join(cache_dir, "AF-P00533-F1-model_v4.pdb")))

    def test_neuraminidase_site_uses_uniprot_residue_numbering(self):
        target = engine.TARGETS["antiviral"]
        self.assertEqual(target["residues"], 470)
        self.assertEqual(target["active_site"], [119, 152, 153, 278, 279, 294])

    def test_missing_model_fallback_logs_heuristic_pocket(self):
        target = engine.TARGETS["antiviral"]
        with patch("engine.fetch_alphafold_pdb", side_effect=OSError("not found")):
            events = list(engine.alphafold_predict(target, 1))

        start = events[0]
        self.assertEqual(start["source"], "offline-fallback")
        self.assertIn("포켓=중심부 휴리스틱", start["note"])
        self.assertEqual(start["afdb"], None)


if __name__ == "__main__":
    unittest.main()
