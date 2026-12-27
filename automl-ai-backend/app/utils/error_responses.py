# app/utils/error_responses.py
"""
Standardized error response utilities for consistent API error handling.
All error responses follow the same format for better client-side handling.
"""
from fastapi import HTTPException
from typing import Optional, Dict, Any


class APIError(HTTPException):
    """
    Custom exception class for API errors with consistent format.
    """
    
    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        suggested_action: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize API error.
        
        Args:
            status_code: HTTP status code
            error_code: Machine-readable error code (e.g., "SESSION_NOT_FOUND")
            message: Human-readable error message
            suggested_action: Suggested action for the user
            details: Additional error details
        """
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.suggested_action = suggested_action
        self.details = details or {}
        
        super().__init__(status_code=status_code, detail=self.to_dict())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error to dictionary format."""
        error_dict = {
            "error": self.error_code,
            "message": self.message,
        }
        
        if self.suggested_action:
            error_dict["suggested_action"] = self.suggested_action
        
        if self.details:
            error_dict["details"] = self.details
        
        return error_dict
