"""Adapter between ALFWorld and SimpleMem / OmniSimpleMem."""

import os
import sys
import numpy as np


def _setup_simplemem(simplemem_path):
    """Add SimpleMem to path and patch sqlite3, avoiding local module conflicts."""
    __import__('sys').modules['sqlite3'] = __import__('pysqlite3')
    # Remove current dir and '.' from path to avoid conflicts with local utils.py
    cwd = os.path.dirname(os.path.abspath(__file__))
    path_backup = sys.path[:]
    sys.path = [p for p in sys.path
                if os.path.abspath(p) != cwd and p != '.' and p != '']
    if simplemem_path not in sys.path:
        sys.path.insert(0, simplemem_path)
    # Remove cached local 'utils' module if loaded
    if 'utils' in sys.modules:
        local_utils = sys.modules['utils']
        if hasattr(local_utils, 'setup_simplemem_path'):
            del sys.modules['utils']
    return path_backup


class MemoryInterface:
    """Wraps SimpleMem for ALFWorld use."""

    def __init__(self, simplemem_path, db_path, table_name="alfworld",
                 window_size=5, overlap_size=0, clear_db=False,
                 api_key=None, base_url=None, model=None):
        path_backup = _setup_simplemem(simplemem_path)

        # Patch SimpleMem config before importing
        import config as sm_config
        if api_key:
            sm_config.OPENAI_API_KEY = api_key
        if base_url:
            sm_config.OPENAI_BASE_URL = base_url
        if model:
            sm_config.LLM_MODEL = model
        sm_config.WINDOW_SIZE = window_size
        sm_config.OVERLAP_SIZE = overlap_size
        sm_config.LANCEDB_PATH = db_path

        from main import SimpleMemSystem
        from models.memory_entry import Dialogue as _Dialogue
        self._Dialogue = _Dialogue

        self.simplemem = SimpleMemSystem(
            api_key=api_key or sm_config.OPENAI_API_KEY,
            model=model or sm_config.LLM_MODEL,
            base_url=base_url or sm_config.OPENAI_BASE_URL,
            db_path=db_path,
            table_name=table_name,
            clear_db=clear_db,
            enable_planning=False,  # Local LLM can't reliably produce JSON for query analysis
        )
        self.retriever = self.simplemem.hybrid_retriever

        # Restore sys.path
        sys.path = path_backup

    def store_episode(self, dialogues):
        """Store episode dialogues into SimpleMem.

        Args:
            dialogues: list of (speaker, content) tuples
        """
        dialogue_objects = []
        for i, (speaker, content) in enumerate(dialogues):
            dialogue_objects.append(self._Dialogue(
                dialogue_id=i,
                speaker=speaker,
                content=content,
            ))
        self.simplemem.add_dialogues(dialogue_objects)

    def finalize(self):
        """Flush remaining buffer."""
        self.simplemem.finalize()

    def retrieve(self, query, top_k=3):
        """Retrieve relevant memory entries."""
        entries = self.retriever.retrieve(query)
        return entries[:top_k]

    def get_all_memories(self):
        """Get all stored memories (for debugging)."""
        return self.simplemem.get_all_memories()


def _setup_omnimem(omnimem_path):
    """Add OmniSimpleMem to path, avoiding local module conflicts."""
    cwd = os.path.dirname(os.path.abspath(__file__))
    path_backup = sys.path[:]
    sys.path = [p for p in sys.path
                if os.path.abspath(p) != cwd and p != '.' and p != '']
    if omnimem_path not in sys.path:
        sys.path.insert(0, omnimem_path)
    return path_backup


class OmniMemoryInterface:
    """Wraps OmniSimpleMem for ALFWorld visual mode."""

    def __init__(self, omnimem_path, data_dir, api_key=None, base_url=None,
                 model=None, clear_db=False):
        path_backup = _setup_omnimem(omnimem_path)

        from omni_memory.orchestrator import OmniMemoryOrchestrator
        from omni_memory.core.config import OmniMemoryConfig

        config = OmniMemoryConfig()
        config.embedding.model_name = "all-MiniLM-L6-v2"
        config.embedding.embedding_dim = 384
        config.embedding.visual_embedding_model = "UCSC-VLAA/openvision-vit-large-patch14-224"
        config.embedding.visual_embedding_dim = 768

        if api_key:
            config.llm.api_key = api_key
        if base_url:
            config.llm.api_base_url = base_url
        if model:
            config.llm.summary_model = model
            config.llm.query_model = model
            config.llm.caption_model = model

        config.storage.base_dir = data_dir
        config.storage.cold_storage_dir = os.path.join(data_dir, "cold_storage")
        config.storage.index_dir = os.path.join(data_dir, "index")
        # Patch missing fields in config dataclasses
        for attr, default in [
            ('organize_by_date', True),
            ('organize_by_modality', True),
            ('s3_bucket', ''),
            ('s3_prefix', ''),
            ('auto_cleanup_enabled', False),
        ]:
            if not hasattr(config.storage, attr):
                setattr(config.storage, attr, default)
        for attr, default in [
            ('summarize_on_close', False),
            ('max_maus_for_summary', 10),
        ]:
            if not hasattr(config.event, attr):
                setattr(config.event, attr, default)

        if clear_db and os.path.exists(data_dir):
            import shutil
            shutil.rmtree(data_dir)

        self.orchestrator = OmniMemoryOrchestrator(config=config, data_dir=data_dir)

        sys.path = path_backup

    def store_text(self, text, tags=None):
        """Store text observation."""
        self.orchestrator.add_text(text, tags=tags)

    def store_image(self, image_array, tags=None):
        """Store numpy frame from AI2-THOR (300x300x3 uint8)."""
        self.orchestrator.add_image(image_array, tags=tags)

    def store_episode(self, dialogues, key_frames=None):
        """Store compressed trajectory with optional key frames."""
        for speaker, content in dialogues:
            self.orchestrator.add_text(f"[{speaker}] {content}",
                                       tags=["trajectory"])
        if key_frames:
            for frame in key_frames:
                self.orchestrator.add_image(frame, tags=["trajectory"])

    def retrieve(self, query, top_k=3):
        """Retrieve memories. Returns list of dicts with 'summary' etc."""
        result = self.orchestrator.query(query, top_k=top_k)
        return result.items

    def finalize(self):
        """Save state."""
        self.orchestrator.close()

    def get_stats(self):
        """Get memory stats for debugging."""
        if hasattr(self.orchestrator, 'get_stats'):
            return self.orchestrator.get_stats()
        return {}
