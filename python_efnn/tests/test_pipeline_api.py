"""Basic API-level tests for EFNNPipeline.

This test is dependency-aware and skips automatically when numpy is absent.
"""

import importlib.util
import unittest


@unittest.skipIf(importlib.util.find_spec("numpy") is None, "numpy is not available in this environment")
class TestPipelineAPI(unittest.TestCase):
    def test_pipeline_init(self):
        from python_efnn.pipeline import EFNNPipeline, EFNNConfig

        pipe = EFNNPipeline(EFNNConfig())
        self.assertIsNone(pipe.rede)
        self.assertIsNone(pipe.best_selected_vars)
        self.assertIsNone(pipe.indices_selecionados)
