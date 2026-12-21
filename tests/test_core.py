from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock
from langchain_core.documents import Document
from src.aliases import normalize
from src.retrieval import Corpus, fuse
from src.query import route, retrieve
from src.documents import read_file, split_documents, source_name
from evaluation.run import metrics


class CoreTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "糖醋排骨.md").write_text(
            "# 糖醋排骨\n## 原料\n排骨 300g\n## 步骤\n收汁", "utf8"
        )
        self.data = Corpus(self.root)

    def test_normalize(self):
        self.assertEqual(
            normalize(self.data, "糖醋 小排 两人份不要辣"), "糖醋排骨 两人份不要辣"
        )

    def test_no_guess(self):
        q = "红烧小排和糖醋里脊"
        self.assertEqual(normalize(self.data, q), q)

    def test_exact_title_wins(self):
        (self.root / "糖醋小排.md").write_text("另一个版本", "utf8")
        self.assertEqual(normalize(Corpus(self.root), "糖醋小排"), "糖醋小排")

    def test_parent_lookup(self):
        mock = MagicMock()
        mock.hybrid_search.return_value = self.data.chunks
        hits, docs = retrieve(self.data, mock, "糖醋小排")
        mock.hybrid_search.assert_called_once_with("糖醋排骨", 5)
        self.assertGreaterEqual(len(hits), 2)
        self.assertEqual(len(docs), 1)
        self.assertIn("300g", docs[0].page_content)
        self.assertIn("收汁", docs[0].page_content)

    def test_rrf_does_not_mutate_cached_documents(self):
        a, b = self.data.chunks[:2]
        output = fuse([a, b], [b])
        self.assertEqual(output[0].page_content, b.page_content)
        self.assertAlmostEqual(output[0].metadata["rrf_score"], 1 / 61 + 1 / 62)
        self.assertNotIn("rrf_score", b.metadata)

    def test_invalid_plan(self):
        llm = MagicMock()
        llm.bind.return_value.invoke.return_value.content = (
            '{"intent":"做法","query":" "}'
        )
        with self.assertRaises(ValueError):
            route(llm, "怎么做")

    def test_documents(self):
        self.assertEqual(
            source_name(
                Document(page_content="x", metadata={"source": "a.pdf", "page": 2})
            ),
            "a.pdf 第2页",
        )
        with self.assertRaises(ValueError):
            split_documents(read_file("empty.txt", b" "))
        with self.assertRaises(ValueError):
            split_documents([], 20, 20)
        with self.assertRaises(ValueError):
            read_file("a.exe", b"noop")

    def test_metrics_include_misses(self):
        self.assertEqual(metrics([1, 2, 0]), [1, 2, 0.5])
