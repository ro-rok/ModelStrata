"""
Structured logging utility for observability.
"""
import logging
import json
from datetime import datetime
from typing import Optional, Dict, Any
from contextvars import ContextVar

# Context variables for request tracking
request_id_var: ContextVar[Optional[str]] = ContextVar('request_id', default=None)
session_id_var: ContextVar[Optional[str]] = ContextVar('session_id', default=None)
job_id_var: ContextVar[Optional[str]] = ContextVar('job_id', default=None)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)

logger = logging.getLogger(__name__)


class StructuredLogger:
    """Structured logger with context support."""
    
    @staticmethod
    def _build_log_entry(
        level: str,
        message: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Build structured log entry."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": level,
            "message": message,
        }
        
        # Add context variables
        request_id = request_id_var.get()
        if request_id:
            entry["request_id"] = request_id
        
        session_id = session_id_var.get()
        if session_id:
            entry["session_id"] = session_id
        
        job_id = job_id_var.get()
        if job_id:
            entry["job_id"] = job_id
        
        # Add additional fields
        entry.update(kwargs)
        
        return entry
    
    @staticmethod
    def info(message: str, **kwargs):
        """Log info message."""
        entry = StructuredLogger._build_log_entry("INFO", message, **kwargs)
        logger.info(json.dumps(entry))
    
    @staticmethod
    def error(message: str, **kwargs):
        """Log error message."""
        entry = StructuredLogger._build_log_entry("ERROR", message, **kwargs)
        logger.error(json.dumps(entry))
    
    @staticmethod
    def warning(message: str, **kwargs):
        """Log warning message."""
        entry = StructuredLogger._build_log_entry("WARNING", message, **kwargs)
        logger.warning(json.dumps(entry))


# Export convenience functions
log = StructuredLogger
