import os
import tempfile

# Keep test logs out of the project's server.log.
os.environ.setdefault("LOG_FILE", os.path.join(tempfile.gettempdir(), "legal_rag_tests.log"))
