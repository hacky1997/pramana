# Interface/rag_service.py
import time
import utils
from config import get_config

from retrieve.retriever import load_collection
from ingest.generate_embeddings import load_embedding_model
from generate.generator import load_generator, load_prompt_templates
from agent.graph import create_agentic_rag_graph

logger = utils.get_logger(__name__)

class RAGService:
    """
    Singleton service to hold heavy resources in memory and provide a clean 
    API for the FastAPI routes to invoke the Agentic RAG graph.
    """
    def __init__(self):
        self.config = None
        self.agent_app = None
        self.is_ready = False

    def initialize(self):
        """Loads models, templates, database, and compiles the agent graph."""
        logger.info("Initializing RAG Service...")
        
        self.config = get_config()
        utils.ensure_dirs(self.config)

        # 1. Load Vector Database
        logger.info("Loading ChromaDB collection...")
        collection = load_collection(self.config)

        # 2. Load Embedding Model
        logger.info(f"Loading Embedding Model on {self.config['DEVICE']}...")
        embed_model, embed_tokenizer = load_embedding_model(
            self.config["EMBEDDING_MODEL"], self.config["DEVICE"]
        )

        # 3. Load Generation Model (or Client)
        logger.info("Loading Generator Model/Client...")
        gen_model, gen_tokenizer = load_generator(
            self.config["GENERATION_MODEL"], self.config["DEVICE"]
        )

        # 4. Load Prompt Templates
        logger.info("Loading Prompt Templates...")
        templates = load_prompt_templates("prompt_templates.json")

        # 5. Compile the LangGraph
        logger.info("Compiling Agentic RAG Graph...")
        self.agent_app = create_agentic_rag_graph(
            self.config, collection, embed_model, embed_tokenizer, templates
        )
        
        self.is_ready = True
        logger.info("RAG Service is fully initialized and ready.")

    def chat(self, query: str, top_k: int = 5, template_name: str = "default_qa", 
             hybrid: bool = False, rerank: bool = False) -> dict:
        """
        Invokes the agentic graph with the user's query and formats the response.
        """
        if not self.is_ready:
            raise RuntimeError("RAG Service is not initialized yet.")

        logger.info(f"Processing query: '{query}' (top_k={top_k}, template={template_name})")

        t0 = time.time()

        # Initialize the state exactly as your CLI did
        initial_state = {
            "original_query": query,
            "current_query": query,
            "sub_queries": [],
            "retrieved_chunks": [],
            "generation": "",
            "loop_count": 0,
            "web_search_count": 0,
            "route_decision": "",
            "grader_decision": "",
            "domain_check": "",
        }

        # Run the compiled LangGraph workflow
        final_state = self.agent_app.invoke(initial_state)
        latency = round(time.time() - t0, 2)

        # Extract unique sources to display in the UI
        sources = [
            f"{chunk.metadata.get('source', 'Web')} (chunk #{chunk.metadata.get('chunk_index', '0')})"
            for chunk in final_state.get("retrieved_chunks", [])
        ]
        unique_sources = list(dict.fromkeys(sources))

        logger.info(f"Query answered in {latency}s. Loops: {final_state['loop_count']}")

        # Return a structured dictionary for the FastAPI JSON response
        return {
            "answer": final_state.get("generation", "Error: No answer generated."),
            "sources": unique_sources,
            "latency": latency,
            "loops": final_state.get("loop_count", 0),
            "web_searches": final_state.get("web_search_count", 0)
        }

# Global singleton instance to be imported by the FastAPI app
rag_service = RAGService()