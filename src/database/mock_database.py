"""
Mock Database System for Multi-Task Learning

This module provides a mock database system for storing and retrieving
experiment data, model checkpoints, and training metrics.
"""

import sqlite3
import json
import pickle
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import logging
from datetime import datetime
import hashlib

logger = logging.getLogger(__name__)


class MockDatabase:
    """
    Mock database system using SQLite for storing experiment data.
    """
    
    def __init__(self, db_path: str = "./data/experiments.db"):
        """
        Initialize the mock database.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._init_database()
        logger.info(f"Mock database initialized at {self.db_path}")
    
    def _init_database(self) -> None:
        """Initialize database tables."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Experiments table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    description TEXT,
                    config TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    status TEXT DEFAULT 'running'
                )
            """)
            
            # Training runs table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS training_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER,
                    run_name TEXT,
                    config TEXT,
                    start_time TIMESTAMP,
                    end_time TIMESTAMP,
                    status TEXT,
                    best_val_loss REAL,
                    final_test_accuracy REAL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments (id)
                )
            """)
            
            # Metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    epoch INTEGER,
                    metric_name TEXT,
                    metric_value REAL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES training_runs (id)
                )
            """)
            
            # Model checkpoints table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    epoch INTEGER,
                    checkpoint_path TEXT,
                    model_hash TEXT,
                    file_size INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES training_runs (id)
                )
            """)
            
            # Predictions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    sample_id INTEGER,
                    true_digit INTEGER,
                    true_binary INTEGER,
                    pred_digit INTEGER,
                    pred_binary INTEGER,
                    digit_confidence REAL,
                    binary_confidence REAL,
                    FOREIGN KEY (run_id) REFERENCES training_runs (id)
                )
            """)
            
            conn.commit()
    
    def create_experiment(self, 
                         name: str,
                         description: str = "",
                         config: Dict[str, Any] = None) -> int:
        """
        Create a new experiment.
        
        Args:
            name: Experiment name
            description: Experiment description
            config: Experiment configuration
            
        Returns:
            Experiment ID
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            config_json = json.dumps(config) if config else None
            
            cursor.execute("""
                INSERT INTO experiments (name, description, config)
                VALUES (?, ?, ?)
            """, (name, description, config_json))
            
            experiment_id = cursor.lastrowid
            conn.commit()
            
            logger.info(f"Created experiment '{name}' with ID {experiment_id}")
            return experiment_id
    
    def create_training_run(self,
                           experiment_id: int,
                           run_name: str,
                           config: Dict[str, Any]) -> int:
        """
        Create a new training run.
        
        Args:
            experiment_id: Parent experiment ID
            run_name: Name of the training run
            config: Training configuration
            
        Returns:
            Training run ID
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            config_json = json.dumps(config)
            start_time = datetime.now()
            
            cursor.execute("""
                INSERT INTO training_runs (experiment_id, run_name, config, start_time, status)
                VALUES (?, ?, ?, ?, ?)
            """, (experiment_id, run_name, config_json, start_time, 'running'))
            
            run_id = cursor.lastrowid
            conn.commit()
            
            logger.info(f"Created training run '{run_name}' with ID {run_id}")
            return run_id
    
    def log_metrics(self,
                   run_id: int,
                   epoch: int,
                   metrics: Dict[str, float]) -> None:
        """
        Log training metrics for an epoch.
        
        Args:
            run_id: Training run ID
            epoch: Epoch number
            metrics: Dictionary of metric names and values
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            for metric_name, metric_value in metrics.items():
                cursor.execute("""
                    INSERT INTO metrics (run_id, epoch, metric_name, metric_value)
                    VALUES (?, ?, ?, ?)
                """, (run_id, epoch, metric_name, metric_value))
            
            conn.commit()
    
    def save_model_checkpoint(self,
                            run_id: int,
                            epoch: int,
                            model_state: Dict[str, Any],
                            checkpoint_dir: str) -> str:
        """
        Save model checkpoint and record in database.
        
        Args:
            run_id: Training run ID
            epoch: Epoch number
            model_state: Model state dictionary
            checkpoint_dir: Directory to save checkpoint
            
        Returns:
            Path to saved checkpoint
        """
        import torch
        
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"checkpoint_run_{run_id}_epoch_{epoch}.pth"
        
        # Save checkpoint
        torch.save(model_state, checkpoint_path)
        
        # Calculate file hash and size
        with open(checkpoint_path, 'rb') as f:
            file_content = f.read()
            file_hash = hashlib.md5(file_content).hexdigest()
            file_size = len(file_content)
        
        # Record in database
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO model_checkpoints (run_id, epoch, checkpoint_path, model_hash, file_size)
                VALUES (?, ?, ?, ?, ?)
            """, (run_id, epoch, str(checkpoint_path), file_hash, file_size))
            
            conn.commit()
        
        logger.info(f"Saved checkpoint for run {run_id}, epoch {epoch}")
        return str(checkpoint_path)
    
    def log_predictions(self,
                       run_id: int,
                       predictions: List[Dict[str, Any]]) -> None:
        """
        Log model predictions.
        
        Args:
            run_id: Training run ID
            predictions: List of prediction dictionaries
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            for pred in predictions:
                cursor.execute("""
                    INSERT INTO predictions (
                        run_id, sample_id, true_digit, true_binary,
                        pred_digit, pred_binary, digit_confidence, binary_confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    run_id,
                    pred.get('sample_id'),
                    pred.get('true_digit'),
                    pred.get('true_binary'),
                    pred.get('pred_digit'),
                    pred.get('pred_binary'),
                    pred.get('digit_confidence'),
                    pred.get('binary_confidence')
                ))
            
            conn.commit()
    
    def get_experiment(self, experiment_id: int) -> Optional[Dict[str, Any]]:
        """Get experiment by ID."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM experiments WHERE id = ?
            """, (experiment_id,))
            
            row = cursor.fetchone()
            if row:
                return {
                    'id': row[0],
                    'name': row[1],
                    'description': row[2],
                    'config': json.loads(row[3]) if row[3] else None,
                    'created_at': row[4],
                    'status': row[5]
                }
            return None
    
    def get_training_runs(self, experiment_id: int) -> List[Dict[str, Any]]:
        """Get all training runs for an experiment."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM training_runs WHERE experiment_id = ?
                ORDER BY start_time DESC
            """, (experiment_id,))
            
            runs = []
            for row in cursor.fetchall():
                runs.append({
                    'id': row[0],
                    'experiment_id': row[1],
                    'run_name': row[2],
                    'config': json.loads(row[3]) if row[3] else None,
                    'start_time': row[4],
                    'end_time': row[5],
                    'status': row[6],
                    'best_val_loss': row[7],
                    'final_test_accuracy': row[8]
                })
            
            return runs
    
    def get_metrics(self, run_id: int) -> Dict[str, List[Tuple[int, float]]]:
        """Get all metrics for a training run."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT metric_name, epoch, metric_value FROM metrics
                WHERE run_id = ? ORDER BY epoch, metric_name
            """, (run_id,))
            
            metrics = {}
            for row in cursor.fetchall():
                metric_name, epoch, value = row
                if metric_name not in metrics:
                    metrics[metric_name] = []
                metrics[metric_name].append((epoch, value))
            
            return metrics
    
    def get_best_checkpoint(self, run_id: int) -> Optional[str]:
        """Get the best checkpoint path for a training run."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT checkpoint_path FROM model_checkpoints
                WHERE run_id = ? ORDER BY epoch DESC LIMIT 1
            """, (run_id,))
            
            row = cursor.fetchone()
            return row[0] if row else None
    
    def update_run_status(self, run_id: int, status: str, 
                         best_val_loss: float = None,
                         final_test_accuracy: float = None) -> None:
        """Update training run status."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            if status == 'completed':
                cursor.execute("""
                    UPDATE training_runs 
                    SET status = ?, end_time = ?, best_val_loss = ?, final_test_accuracy = ?
                    WHERE id = ?
                """, (status, datetime.now(), best_val_loss, final_test_accuracy, run_id))
            else:
                cursor.execute("""
                    UPDATE training_runs 
                    SET status = ?
                    WHERE id = ?
                """, (status, run_id))
            
            conn.commit()
    
    def get_experiment_summary(self, experiment_id: int) -> Dict[str, Any]:
        """Get comprehensive experiment summary."""
        experiment = self.get_experiment(experiment_id)
        if not experiment:
            return {}
        
        runs = self.get_training_runs(experiment_id)
        
        summary = {
            'experiment': experiment,
            'total_runs': len(runs),
            'completed_runs': len([r for r in runs if r['status'] == 'completed']),
            'runs': runs
        }
        
        # Add best performance metrics
        if runs:
            best_runs = [r for r in runs if r['best_val_loss'] is not None]
            if best_runs:
                best_run = min(best_runs, key=lambda x: x['best_val_loss'])
                summary['best_run'] = best_run
        
        return summary
    
    def cleanup_old_checkpoints(self, days_old: int = 30) -> int:
        """Clean up old checkpoints."""
        cutoff_date = datetime.now().timestamp() - (days_old * 24 * 60 * 60)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Get old checkpoints
            cursor.execute("""
                SELECT checkpoint_path FROM model_checkpoints
                WHERE created_at < ?
            """, (cutoff_date,))
            
            old_checkpoints = cursor.fetchall()
            
            # Delete files and database records
            deleted_count = 0
            for (checkpoint_path,) in old_checkpoints:
                try:
                    Path(checkpoint_path).unlink()
                    deleted_count += 1
                except FileNotFoundError:
                    pass
            
            cursor.execute("""
                DELETE FROM model_checkpoints WHERE created_at < ?
            """, (cutoff_date,))
            
            conn.commit()
        
        logger.info(f"Cleaned up {deleted_count} old checkpoints")
        return deleted_count


class ExperimentManager:
    """
    High-level experiment management interface.
    """
    
    def __init__(self, db_path: str = "./data/experiments.db"):
        """Initialize experiment manager."""
        self.db = MockDatabase(db_path)
        self.current_experiment_id = None
        self.current_run_id = None
    
    def start_experiment(self, name: str, description: str = "", 
                        config: Dict[str, Any] = None) -> int:
        """Start a new experiment."""
        self.current_experiment_id = self.db.create_experiment(name, description, config)
        return self.current_experiment_id
    
    def start_run(self, run_name: str, config: Dict[str, Any]) -> int:
        """Start a new training run."""
        if not self.current_experiment_id:
            raise ValueError("No active experiment. Call start_experiment first.")
        
        self.current_run_id = self.db.create_training_run(
            self.current_experiment_id, run_name, config
        )
        return self.current_run_id
    
    def log_epoch_metrics(self, epoch: int, metrics: Dict[str, float]) -> None:
        """Log metrics for current epoch."""
        if not self.current_run_id:
            raise ValueError("No active run. Call start_run first.")
        
        self.db.log_metrics(self.current_run_id, epoch, metrics)
    
    def save_checkpoint(self, epoch: int, model_state: Dict[str, Any], 
                       checkpoint_dir: str) -> str:
        """Save checkpoint for current run."""
        if not self.current_run_id:
            raise ValueError("No active run. Call start_run first.")
        
        return self.db.save_model_checkpoint(
            self.current_run_id, epoch, model_state, checkpoint_dir
        )
    
    def complete_run(self, best_val_loss: float, final_test_accuracy: float) -> None:
        """Mark current run as completed."""
        if not self.current_run_id:
            raise ValueError("No active run.")
        
        self.db.update_run_status(
            self.current_run_id, 'completed', best_val_loss, final_test_accuracy
        )
        self.current_run_id = None
    
    def get_experiment_results(self) -> Dict[str, Any]:
        """Get results for current experiment."""
        if not self.current_experiment_id:
            raise ValueError("No active experiment.")
        
        return self.db.get_experiment_summary(self.current_experiment_id)
