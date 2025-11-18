"""Storage for interaction records."""

import sqlite3
import json
from typing import List, Dict, Optional
from datetime import datetime
import os


class InteractionStore:
    """Persistent storage for task interactions."""

    def __init__(self, db_path: str):
        """
        Initialize the interaction store.

        Args:
            db_path: Path to SQLite database
        """
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initialize the database schema."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT NOT NULL,
                response TEXT NOT NULL,
                success INTEGER NOT NULL,
                lora_used TEXT,
                failure_reason TEXT,
                execution_time REAL,
                timestamp REAL NOT NULL,
                metadata TEXT
            )
        """)

        conn.commit()
        conn.close()

    def save_interaction(
        self,
        task: str,
        response: str,
        success: bool,
        lora_used: Optional[str] = None,
        failure_reason: Optional[str] = None,
        execution_time: Optional[float] = None,
        metadata: Optional[Dict] = None
    ) -> int:
        """
        Save an interaction record.

        Args:
            task: Task description
            response: Model's response
            success: Whether task succeeded
            lora_used: ID of LoRA used (if any)
            failure_reason: Reason for failure (if failed)
            execution_time: Time taken to execute
            metadata: Additional metadata

        Returns:
            ID of saved interaction
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        timestamp = datetime.now().timestamp()
        metadata_json = json.dumps(metadata) if metadata else None

        cursor.execute("""
            INSERT INTO interactions
            (task, response, success, lora_used, failure_reason, execution_time, timestamp, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            task,
            response,
            1 if success else 0,
            lora_used,
            failure_reason,
            execution_time,
            timestamp,
            metadata_json
        ))

        interaction_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return interaction_id

    def get_interaction(self, interaction_id: int) -> Optional[Dict]:
        """Get a specific interaction by ID."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT id, task, response, success, lora_used, failure_reason,
                   execution_time, timestamp, metadata
            FROM interactions
            WHERE id = ?
        """, (interaction_id,))

        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return self._row_to_dict(row)

    def get_all_interactions(self, limit: Optional[int] = None) -> List[Dict]:
        """Get all interactions, optionally limited."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = """
            SELECT id, task, response, success, lora_used, failure_reason,
                   execution_time, timestamp, metadata
            FROM interactions
            ORDER BY timestamp DESC
        """

        if limit:
            query += f" LIMIT {limit}"

        cursor.execute(query)
        rows = cursor.fetchall()
        conn.close()

        return [self._row_to_dict(row) for row in rows]

    def get_interactions_by_lora(self, lora_id: str) -> List[Dict]:
        """Get all interactions that used a specific LoRA."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT id, task, response, success, lora_used, failure_reason,
                   execution_time, timestamp, metadata
            FROM interactions
            WHERE lora_used = ?
            ORDER BY timestamp DESC
        """, (lora_id,))

        rows = cursor.fetchall()
        conn.close()

        return [self._row_to_dict(row) for row in rows]

    def get_success_rate(self) -> float:
        """Calculate overall success rate."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM interactions WHERE success = 1")
        success_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM interactions")
        total_count = cursor.fetchone()[0]

        conn.close()

        return success_count / total_count if total_count > 0 else 0.0

    def get_statistics(self) -> Dict:
        """Get aggregate statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM interactions")
        total = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM interactions WHERE success = 1")
        successes = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(DISTINCT lora_used) FROM interactions WHERE lora_used IS NOT NULL")
        unique_loras = cursor.fetchone()[0]

        cursor.execute("SELECT AVG(execution_time) FROM interactions WHERE execution_time IS NOT NULL")
        avg_time = cursor.fetchone()[0] or 0.0

        conn.close()

        return {
            "total_interactions": total,
            "successes": successes,
            "failures": total - successes,
            "success_rate": successes / total if total > 0 else 0.0,
            "unique_loras_used": unique_loras,
            "avg_execution_time": avg_time
        }

    def _row_to_dict(self, row) -> Dict:
        """Convert database row to dictionary."""
        metadata = json.loads(row[8]) if row[8] else {}

        return {
            "id": row[0],
            "task": row[1],
            "response": row[2],
            "success": bool(row[3]),
            "lora_used": row[4],
            "failure_reason": row[5],
            "execution_time": row[6],
            "timestamp": row[7],
            "metadata": metadata
        }
