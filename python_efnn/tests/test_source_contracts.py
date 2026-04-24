"""Static contract tests that do not require third-party dependencies."""

from __future__ import annotations

import ast
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestPipelineSourceContracts(unittest.TestCase):
    def _load_ast(self, rel_path: str) -> ast.Module:
        src = (ROOT / rel_path).read_text(encoding="utf-8")
        return ast.parse(src)

    def test_pipeline_class_and_methods_exist(self):
        tree = self._load_ast("pipeline.py")
        class_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EFNNPipeline"]
        self.assertEqual(len(class_nodes), 1)

        method_names = {n.name for n in class_nodes[0].body if isinstance(n, ast.FunctionDef)}
        self.assertIn("fit_offline", method_names)
        self.assertIn("update_online", method_names)
        self.assertIn("predict", method_names)

    def test_config_dataclass_exists(self):
        tree = self._load_ast("pipeline.py")
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EFNNConfig"]
        self.assertEqual(len(classes), 1)

    def test_utils_export_contract(self):
        init_text = (ROOT / "utils" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("de2bi", init_text)
        self.assertIn("bi2de", init_text)
        self.assertIn("ordered_test_train", init_text)


if __name__ == "__main__":
    unittest.main()
