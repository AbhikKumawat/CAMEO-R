"""Episodic memory store with version tracking and FAISS cosine retrieval (PDF Eq. 1).

Episode representation:
    m_i = (task_i, x_i, a_i, y_i, e_i, v_i)

Semantic cosine similarity R_i = e_q^T e_i / (||e_q|| ||e_i||) is computed via
FAISS IndexFlatIP strictly to select candidate memories. It NEVER overrides
physical transferability checks.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

EMBED_DIM: int = 128


def compute_text_embedding(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Deterministic L2-normalized bag-of-tokens + char-trigram embedding.

    Runs locally with zero external model downloads or GPU requirements while
    producing reliable semantic similarity across task/object descriptions.
    """
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
    tokens = cleaned.split()
    if not tokens:
        vec[0] = 1.0
        return vec

    features: List[Tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        padded = f"<{tok}>"
        for i in range(max(0, len(padded) - 2)):
            features.append((f"c:{padded[i:i+3]}", 0.35))
    for i in range(len(tokens) - 1):
        features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.2))

    for feat, weight in features:
        h = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest(), "little")
        idx = h % dim
        sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


@dataclass
class Episode:
    """Single manipulation episode stored in the versioned memory repository."""

    episode_id: str
    task_text: str
    task_type: str  # "grasp" (friction-dependent) or "push" (friction-independent)
    context_x: Dict[str, Any]  # object_mass, object_mu, optional crush_limit
    action_a: Dict[str, Any]  # commanded_force, grasp_offset_xy, grasp_yaw
    outcome_y: int
    embedding_e: np.ndarray = field(default_factory=lambda: np.zeros(EMBED_DIM, dtype=np.float32))
    version_v: int = 1
    post_successes_s: int = 0
    post_failures_f: int = 0
    review_flag: bool = False
    expected_loss_d: float = 0.0
    history: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def friction_dependent(self) -> bool:
        return self.task_type != "push"

    def record_post_change_outcome(self, success: int) -> None:
        """Update current-version post-change outcome counters (s_i, f_i)."""
        if int(success) == 1:
            self.post_successes_s += 1
        elif int(success) == 0:
            self.post_failures_f += 1
        else:
            raise ValueError(f"Expected binary outcome 0/1, got {success}")

    def fork_new_version(self, reason: str = "confirmed_wear") -> None:
        """Preserve current record in history and start a new memory version."""
        self.history.append(
            {
                "version_v": self.version_v,
                "post_successes_s": self.post_successes_s,
                "post_failures_f": self.post_failures_f,
                "review_flag": self.review_flag,
                "expected_loss_d": self.expected_loss_d,
                "reason": reason,
            }
        )
        self.version_v += 1
        self.post_successes_s = 0
        self.post_failures_f = 0


class EpisodeStore:
    """Versioned episodic memory bank backed by FAISS exact cosine search."""

    def __init__(self, embed_dim: int = EMBED_DIM) -> None:
        self.embed_dim = embed_dim
        self.episodes: List[Episode] = []
        self._by_id: Dict[str, Episode] = {}
        self._index = faiss.IndexFlatIP(embed_dim)

    def __len__(self) -> int:
        return len(self.episodes)

    def add(self, episode: Episode) -> None:
        """Store an episode and index its L2-normalized embedding in FAISS."""
        if episode.episode_id in self._by_id:
            raise ValueError(f"Duplicate episode_id: {episode.episode_id}")
        if episode.embedding_e.shape != (self.embed_dim,) or np.linalg.norm(episode.embedding_e) < 1e-6:
            episode.embedding_e = compute_text_embedding(episode.task_text, dim=self.embed_dim)
        else:
            emb = episode.embedding_e.astype(np.float32)
            episode.embedding_e = emb / max(float(np.linalg.norm(emb)), 1e-12)

        self.episodes.append(episode)
        self._by_id[episode.episode_id] = episode
        self._index.add(episode.embedding_e.reshape(1, -1))

    def get(self, episode_id: str) -> Episode:
        return self._by_id[episode_id]

    def all_episodes(self) -> List[Episode]:
        return list(self.episodes)

    def retrieve(self, query_text: str, top_k: int = 5) -> List[Tuple[Episode, float]]:
        """Retrieve top-k semantically similar candidates by cosine similarity."""
        if not self.episodes:
            return []
        k = min(int(top_k), len(self.episodes))
        q = compute_text_embedding(query_text, dim=self.embed_dim).reshape(1, -1)
        scores, indices = self._index.search(q, k)
        out: List[Tuple[Episode, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                out.append((self.episodes[int(idx)], float(score)))
        return out


if __name__ == "__main__":
    print("=== Unit Test: memory/store.py ===")
    store = EpisodeStore()
    samples = [
        Episode(
            "mem_fragile_slip",
            "grasp fragile red cup slippery side face lift",
            "grasp",
            {"object_mass": 0.45, "object_mu": 0.45, "crush_limit": 10.0},
            {"commanded_force": 7.0, "grasp_offset_xy": (0.0, 0.0)},
            1,
        ),
        Episode(
            "mem_fragile_patch",
            "grasp fragile red cup textured rubber handle patch lift",
            "grasp",
            {"object_mass": 0.45, "object_mu": 0.85, "crush_limit": 10.0},
            {"commanded_force": 8.5, "grasp_offset_xy": (0.0, 0.0)},
            1,
        ),
        Episode(
            "mem_heavy_block",
            "grasp heavy steel block firm lift",
            "grasp",
            {"object_mass": 0.80, "object_mu": 0.55},
            {"commanded_force": 18.0, "grasp_offset_xy": (0.0, 0.0)},
            1,
        ),
        Episode(
            "mem_flat_push",
            "push flat wooden block across table without grasping",
            "push",
            {"object_mass": 0.50, "object_mu": 0.50},
            {"commanded_force": 6.0, "grasp_offset_xy": (0.0, 0.0)},
            1,
        ),
    ]
    for ep in samples:
        store.add(ep)

    hits = store.retrieve("grasp fragile red cup lift", top_k=3)
    for ep, score in hits:
        print(f"  query hit: {ep.episode_id:<20s} cosine={score:.3f} task='{ep.task_text}'")
    assert hits[0][0].episode_id in ("mem_fragile_slip", "mem_fragile_patch")
    assert hits[2][0].episode_id != "mem_flat_push" or hits[0][1] > hits[2][1]

    # Verify version forking preserves history
    ep0 = store.get("mem_fragile_slip")
    ep0.record_post_change_outcome(0)
    ep0.fork_new_version(reason="unit_test")
    assert ep0.version_v == 2 and ep0.post_failures_f == 0 and len(ep0.history) == 1
    assert ep0.history[0]["post_failures_f"] == 1
    print("Version fork history check OK.")
    print("PASS: memory/store.py unit test passed!")
