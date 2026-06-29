import logging
from contextlib import asynccontextmanager
from typing import List
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.future import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import engine, Base, get_db
from app.models import (
    SessionLog, 
    DebateRequest, 
    DebateResponse, 
    CouncilOutputs, 
    AgentResponseDetail
)
from app.agents.council import run_council_debate

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================================
# FastAPI Lifespan (Startup / Shutdown)
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Create tables if they do not exist
    logger.info("Initializing database and tables...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database initialization complete.")
    yield
    # Shutdown logic (if any) can go here
    logger.info("Shutting down FastAPI application...")

# Initialize FastAPI App
app = FastAPI(
    title="Multi-Provider Multi-Agent Council API",
    description="Orchestrator for Gemini, Claude, and Grok parallel debate loops",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS Middleware for React frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For dev simplicity; refine in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# API Routes
# ==========================================

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "multi-agent-council-api"}


@app.post("/api/council-debate", response_model=DebateResponse)
async def create_council_debate(
    request: DebateRequest, 
    db: AsyncSession = Depends(get_db)
):
    """
    Triggers parallel execution across Gemini, Claude, and Grok,
    synthesizes their reports, persists the session log in SQLite,
    and returns the structured results.
    """
    prompt = request.user_prompt.strip()
    if not prompt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Prompt cannot be empty."
        )
    
    logger.info(f"Running council debate for prompt: '{prompt[:50]}...'")
    
    try:
        # Run parallel agent council + aggregator
        council_outputs, final_synthesis = await run_council_debate(prompt)
        
        # Save session logs into DB
        db_log = SessionLog(
            prompt=prompt,
            analyst_response=council_outputs["analyst"],
            creative_response=council_outputs["creative"],
            skeptic_response=council_outputs["skeptic"],
            final_synthesis=final_synthesis
        )
        db.add(db_log)
        await db.commit()
        await db.refresh(db_log)
        
        return DebateResponse(
            id=db_log.id,
            status="success",
            prompt=db_log.prompt,
            council_outputs=CouncilOutputs(
                analyst=AgentResponseDetail(**council_outputs["analyst"]),
                creative=AgentResponseDetail(**council_outputs["creative"]),
                skeptic=AgentResponseDetail(**council_outputs["skeptic"])
            ),
            final_synthesis=db_log.final_synthesis,
            created_at=db_log.created_at
        )
        
    except Exception as e:
        logger.error(f"Error executing council debate: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while running the council debate. Details: {str(e)}"
        )


@app.get("/api/sessions", response_model=List[DebateResponse])
async def list_sessions(
    limit: int = 20, 
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieves the history of past council debate sessions.
    """
    try:
        # Query logs sorted by newest first
        result = await db.execute(
            select(SessionLog).order_by(SessionLog.created_at.desc()).limit(limit)
        )
        sessions = result.scalars().all()
        
        response_list = []
        for s in sessions:
            response_list.append(
                DebateResponse(
                    id=s.id,
                    status="success",
                    prompt=s.prompt,
                    council_outputs=CouncilOutputs(
                        analyst=AgentResponseDetail(**s.analyst_response),
                        creative=AgentResponseDetail(**s.creative_response),
                        skeptic=AgentResponseDetail(**s.skeptic_response)
                    ),
                    final_synthesis=s.final_synthesis,
                    created_at=s.created_at
                )
            )
        return response_list
        
    except Exception as e:
        logger.error(f"Error retrieving session logs: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch session history. Details: {str(e)}"
        )


@app.get("/api/sessions/{session_id}", response_model=DebateResponse)
async def get_session_by_id(
    session_id: int, 
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieves a single debate session log by its database ID.
    """
    try:
        result = await db.execute(
            select(SessionLog).where(SessionLog.id == session_id)
        )
        s = result.scalar_one_or_none()
        
        if not s:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session with ID {session_id} not found."
            )
            
        return DebateResponse(
            id=s.id,
            status="success",
            prompt=s.prompt,
            council_outputs=CouncilOutputs(
                analyst=AgentResponseDetail(**s.analyst_response),
                creative=AgentResponseDetail(**s.creative_response),
                skeptic=AgentResponseDetail(**s.skeptic_response)
            ),
            final_synthesis=s.final_synthesis,
            created_at=s.created_at
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching session {session_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve session detail. Details: {str(e)}"
        )
