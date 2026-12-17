import unittest
from pathlib import Path

from rag import NotebookChunk, NotebookRetriever, build_context


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class NotebookRetrievalTests(unittest.TestCase):
    def test_retrieves_relevant_notebook_section(self):
        retriever = NotebookRetriever.from_path(
            PROJECT_ROOT / "Project_Panopticon.ipynb"
        )

        chunks = retriever.retrieve(
            "How is the precision-first threshold selected?"
        )

        self.assertTrue(chunks)
        self.assertTrue(
            any("precision-first threshold" in chunk.title.lower() for chunk in chunks)
        )

    def test_context_stays_within_estimated_token_budget(self):
        context, estimated_tokens, sources = build_context(
            [NotebookChunk(title="Section", text="notebook " * 100)],
            token_budget=10,
        )

        self.assertLessEqual(len(context), 40)
        self.assertLessEqual(estimated_tokens, 10)
        self.assertEqual(sources, ["Section"])


if __name__ == "__main__":
    unittest.main()
