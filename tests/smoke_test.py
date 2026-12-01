"""
tests/smoke_test.py - Integration smoke tests for the Legal RAG pipeline.

Tests every component end-to-end using synthetic data. No GPU required.
Set SKIP_LLM=1 to skip the full-pipeline test.

Run: python -m pytest tests/smoke_test.py -v
  or: python tests/smoke_test.py
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

SKIP_LLM = os.environ.get("SKIP_LLM", "0") == "1"

SYNTHETIC_LEGAL_TEXT = """
CONTRACT AGREEMENT

SECTION 1. PARTIES
This Agreement is entered into between Alpha Corp ("Company") and Beta LLC ("Contractor").

SECTION 2. TERM
The term of this Agreement shall commence on January 1, 2024 and continue until December 31, 2024.

SECTION 3. OBLIGATIONS
2.1 The Contractor shall deliver all services as specified in Schedule A.
2.2 The Company shall pay the Contractor within 30 days of invoice receipt.
2.3 Either party may terminate this Agreement upon 30 days written notice.

SECTION 4. CONFIDENTIALITY
All information exchanged under this Agreement is confidential. Neither party shall disclose
proprietary information to third parties without prior written consent.

SECTION 5. GOVERNING LAW
This Agreement shall be governed by the laws of the State of New York. Any disputes shall be
resolved through binding arbitration in accordance with AAA rules.

ARTICLE 6. INDEMNIFICATION
Each party agrees to indemnify and hold harmless the other party from any claims arising from
their own negligence or wilful misconduct.
""" * 10   # ~2000 words


class TestReadFile(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def test_read_txt_file(self):
        import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from utils import read_file
        path = os.path.join(self.tmpdir, "test.txt")
        with open(path, "w") as f:
            f.write("This is a test legal document.")
        text = read_file(path)
        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 0)

    def test_unsupported_extension_raises(self):
        from utils import read_file
        path = os.path.join(self.tmpdir, "test.xyz")
        with open(path, "w") as f:
            f.write("content")
        with self.assertRaises(ValueError):
            read_file(path)


class TestChunkingStrategies(unittest.TestCase):
    def setUp(self):
        import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    def test_all_strategies(self):
        from ingest.chunking import CHUNKING_STRATEGIES, get_chunker
        for strategy in CHUNKING_STRATEGIES:
            with self.subTest(strategy=strategy):
                chunker = get_chunker(strategy)
                chunks = chunker(SYNTHETIC_LEGAL_TEXT, chunk_size=150, chunk_overlap=15)
                self.assertIsInstance(chunks, list)
                self.assertGreaterEqual(len(chunks), 3, f"{strategy}: expected >= 3 chunks")
                for chunk in chunks:
                    self.assertIsInstance(chunk, str)
                    self.assertGreater(len(chunk.strip()), 0, f"{strategy}: empty chunk found")
                    word_count = len(chunk.split())
                    self.assertLessEqual(
                        word_count, 150 * 3,
                        f"{strategy}: chunk too long ({word_count} words)"
                    )


class TestEmbedding(unittest.TestCase):
    def test_embed_shape(self):
        import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from ingest.generate_embeddings import embed_texts, load_embedding_model
        from utils import load_env
        config = load_env()
        sentences = [
            "The contract is terminated.", "Force majeure applies.",
            "Indemnification clause.", "Governing law is New York.", "Arbitration required.",
        ]
        model, tokenizer = load_embedding_model(config["EMBEDDING_MODEL"], "cpu")
        embeddings = embed_texts(sentences, model, tokenizer, "cpu")
        self.assertEqual(embeddings.shape, (5, 768))


class TestChromaUpsertRetrieve(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def test_upsert_and_retrieve(self):
        import chromadb
        import numpy as np
        client = chromadb.PersistentClient(path=self.tmpdir)
        collection = client.get_or_create_collection(
            "test_col", metadata={"hnsw:space": "cosine"}
        )
        texts = [f"Legal clause number {i}: parties agree to obligations." for i in range(10)]
        vectors = np.random.rand(10, 768).astype("float32")
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        ids = [f"id_{i}" for i in range(10)]
        metas = [{"source": "test.txt", "chunk_index": i} for i in range(10)]
        collection.upsert(ids=ids, embeddings=vectors.tolist(), documents=texts, metadatas=metas)
        query_vec = np.random.rand(768).astype("float32")
        query_vec /= np.linalg.norm(query_vec)
        results = collection.query(
            query_embeddings=[query_vec.tolist()], n_results=3,
            include=["documents", "metadatas", "distances"]
        )
        self.assertEqual(len(results["ids"][0]), 3)


class TestPromptBuilder(unittest.TestCase):
    def test_phi3_format(self):
        import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from generate.generator import build_prompt, load_prompt_templates
        templates = load_prompt_templates("prompt_templates.json")
        prompt = build_prompt("What is breach?", "Context text here.", "default_qa", templates)
        self.assertIn("<|system|>", prompt)
        self.assertIn("<|user|>", prompt)
        self.assertIn("<|assistant|>", prompt)
        self.assertIn("Context text here.", prompt)
        self.assertIn("What is breach?", prompt)


@unittest.skipIf(SKIP_LLM, "SKIP_LLM=1 - skipping full pipeline test")
class TestFullPipelineCPU(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def test_ingest_retrieve_generate(self):
        import os
        from utils import load_env, ensure_dirs

        config = load_env()
        config["CORPUS_DIR"]  = os.path.join(self.tmpdir, "corpus")
        config["VECTOR_DB_DIR"] = os.path.join(self.tmpdir, "db")
        config["RESULTS_DIR"] = os.path.join(self.tmpdir, "results")
        config["DEVICE"]      = "cpu"
        ensure_dirs(config)

        # Write synthetic doc
        doc_path = os.path.join(config["CORPUS_DIR"], "test_doc.txt")
        with open(doc_path, "w") as f:
            f.write(SYNTHETIC_LEGAL_TEXT)

        from ingest.ingest_data import run_ingest
        run_ingest("recursive", 150, 15, force=True, config=config)

        from ingest.generate_embeddings import load_embedding_model
        from retrieve.retriever import load_collection, retrieve
        collection = load_collection(config)
        embed_model, embed_tok = load_embedding_model(config["EMBEDDING_MODEL"], "cpu")
        chunks = retrieve("What are the termination conditions?", collection, embed_model, embed_tok, "cpu", top_k=3)
        self.assertGreater(len(chunks), 0)

        from generate.generator import load_generator, load_prompt_templates, rag_answer
        gen_model, gen_tok = load_generator(config["GENERATION_MODEL"], "cpu")
        templates = load_prompt_templates("prompt_templates.json")
        result = rag_answer("What are the termination conditions?", chunks, gen_model, gen_tok, "cpu", templates=templates)
        self.assertIsInstance(result["answer"], str)
        self.assertGreater(len(result["answer"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)