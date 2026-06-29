from datetime import datetime
from typing import Dict, Any, Optional
from sqlalchemy import Column, Integer, String, Text, DateTime, JSON
from pydantic import BaseModel
from app.database import Base

# ==========================================
# 1. SQLAlchemy Database Models
# ==========================================

class SessionLog(Base):
    __tablename__ = "session_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    prompt = Column(Text, nullable=False)
    
    # Store agent outputs as structured JSON containing content, model, status, and latency
    analyst_response = Column(JSON, nullable=False)
    creative_response = Column(JSON, nullable=False)
    skeptic_response = Column(JSON, nullable=False)
    
    final_synthesis = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

# ==========================================
# 2. Pydantic API Schemas
# ==========================================

class DebateRequest(BaseModel):
    user_prompt: str

class AgentResponseDetail(BaseModel):
    model: str
    content: str
    status: str  # "success" or "error"
    latency_seconds: float

class CouncilOutputs(BaseModel):
    analyst: AgentResponseDetail
    creative: AgentResponseDetail
    skeptic: AgentResponseDetail

class DebateResponse(BaseModel):
    id: Optional[int] = None
    status: str
    prompt: str
    council_outputs: CouncilOutputs
    final_synthesis: str
    created_at: datetime
