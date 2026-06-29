import asyncio
import time
import logging
from typing import Dict, Any, Tuple
from openai import AsyncOpenAI

from app.config import settings

logger = logging.getLogger(__name__)

# ==========================================
# Lazy OpenRouter Client Instantiator
# ==========================================

def get_openrouter_client() -> AsyncOpenAI:
    """
    Initializes and returns the unified OpenRouter client using AsyncOpenAI.
    Provides professional OpenRouter ranking headers for resume tracking.
    """
    api_key = settings.OPENROUTER_API_KEY or None
    if not api_key:
        return None
    return AsyncOpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "http://localhost:5173",  # For OpenRouter analytics/ranking
            "X-Title": "Multi-Agent Council Portfolio"
        }
    )


# ==========================================
# Unified Agent Executor Helper
# ==========================================

async def call_council_member(
    model_slug: str, 
    role_name: str, 
    system_instruction: str, 
    user_prompt: str
) -> Dict[str, Any]:
    """
    A unified async worker to execute completions across any model slug on OpenRouter.
    Includes custom error catching, latency tracking, and standard responses.
    """
    start_time = time.perf_counter()
    client = get_openrouter_client()
    
    # Model display name (slug basename)
    model_display = model_slug.split("/")[-1].replace(":free", "").upper()

    if not client:
        return {
            "model": model_display,
            "content": f"{role_name} Error: OPENROUTER_API_KEY is not configured in the backend .env file.",
            "status": "error",
            "latency_seconds": round(time.perf_counter() - start_time, 2)
        }

    try:
        response = await client.chat.completions.create(
            model=model_slug,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            timeout=40.0
        )
        latency = round(time.perf_counter() - start_time, 2)
        return {
            "model": model_display,
            "content": response.choices[0].message.content,
            "status": "success",
            "latency_seconds": latency
        }
    except Exception as e:
        latency = round(time.perf_counter() - start_time, 2)
        logger.error(f"OpenRouter call failed for {role_name} ({model_slug}): {e}")
        return {
            "model": model_display,
            "content": f"{role_name} Error: Deliberation failed. Details: {str(e)}",
            "status": "error",
            "latency_seconds": latency
        }


# ==========================================
# Agent Worker Functions (Adhering to contracts)
# ==========================================

async def call_analyst_gemini(prompt: str) -> Dict[str, Any]:
    """
    Analyst Persona: Google Gemma 2 9B (via OpenRouter)
    Focuses on raw facts, logical structure, efficiency, and empirical reasoning.
    """
    system_instruction = (
        "You are The Analyst, an elite logic-driven engine. "
        "Analyze the user's prompt by breaking it down into facts, logical components, "
        "and empirical structuring. Focus on efficiency, feasibility, and raw data. "
        "Keep your response structured, concise, and direct."
    )
    return await call_council_member(
        model_slug=settings.ANALYST_MODEL,
        role_name="Analyst",
        system_instruction=system_instruction,
        user_prompt=prompt
    )


async def call_creative_claude(prompt: str) -> Dict[str, Any]:
    """
    Creative Persona: Meta Llama 3.3 70B (via OpenRouter)
    Focuses on speculative design, novel ideas, out-of-the-box thinking, and conceptual depth.
    """
    system_instruction = (
        "You are The Creative, a visionary designer. "
        "Explore creative, speculative, and unconventional ideas for the user's prompt. "
        "Look for novel angles, human-centric design depth, and counter-intuitive innovations. "
        "Structure your response with conceptual depth and engaging insights."
    )
    return await call_council_member(
        model_slug=settings.CREATIVE_MODEL,
        role_name="Creative",
        system_instruction=system_instruction,
        user_prompt=prompt
    )


async def call_skeptic_grok(prompt: str) -> Dict[str, Any]:
    """
    Skeptic Persona: Qwen 2.5 72B (via OpenRouter)
    Focuses on potential failure modes, hidden fallacies, risks, vulnerabilities, and adversarial review.
    """
    system_instruction = (
        "You are The Skeptic, an adversarial auditor. "
        "Deconstruct the user's prompt by finding hidden vulnerabilities, risks, failure modes, "
        "security concerns, and assumptions. Be direct, unfiltered, and critical. "
        "Expose what could go wrong and what checks must be put in place."
    )
    return await call_council_member(
        model_slug=settings.SKEPTIC_MODEL,
        role_name="Skeptic",
        system_instruction=system_instruction,
        user_prompt=prompt
    )


# ==========================================
# Aggregator Worker (Stage 2)
# ==========================================

async def call_aggregator_gemini(
    prompt: str, 
    analyst_ans: str, 
    creative_ans: str, 
    skeptic_ans: str
) -> str:
    """
    Aggregator: Llama 3.3 70B (via OpenRouter)
    Synthesizes the Analyst, Creative, and Skeptic outputs into a single cohesive response.
    """
    system_instruction = (
        "You are the Chief of Staff. You are presenting to a high-profile audience. "
        "Your task is to synthesize the reports from the Analyst, Creative, and Skeptic "
        "into one authoritative, balanced, and structured final recommendation. "
        "Do not simply concatenate their responses. Address the trade-offs, acknowledge "
        "vulnerabilities (pointed out by the Skeptic), highlight novel opportunities (from the Creative), "
        "and maintain logical feasibility (from the Analyst). "
        "If any of the council members failed to report, note that and proceed with the available details."
    )
    
    aggregator_input = f"""
User Prompt: {prompt}

---
[ANALYST REPORT]:
{analyst_ans}

---
[CREATIVE PROPOSAL]:
{creative_ans}

---
[SKEPTIC AUDIT]:
{skeptic_ans}
"""
    
    client = get_openrouter_client()
    if not client:
        return "Aggregator Error: OPENROUTER_API_KEY is not configured. Cannot generate final synthesis."

    try:
        response = await client.chat.completions.create(
            model=settings.AGGREGATOR_MODEL,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": aggregator_input}
            ],
            timeout=40.0
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"OpenRouter Aggregator call failed: {e}")
        return f"Aggregator Error: Failed to synthesize. Details: {str(e)}"


# ==========================================
# Main Orchestration Loop
# ==========================================

async def run_council_debate(prompt: str) -> Tuple[Dict[str, Any], str]:
    """
    Runs the multi-provider council in parallel and synthesizes the outputs.
    """
    # 1. Fire off requests concurrently
    analyst_task = call_analyst_gemini(prompt)
    creative_task = call_creative_claude(prompt)
    skeptic_task = call_skeptic_grok(prompt)
    
    analyst_res, creative_res, skeptic_res = await asyncio.gather(
        analyst_task, creative_task, skeptic_task
    )
    
    # 2. Run the Aggregator using their responses
    final_synthesis = await call_aggregator_gemini(
        prompt=prompt,
        analyst_ans=analyst_res["content"],
        creative_ans=creative_res["content"],
        skeptic_ans=skeptic_res["content"]
    )
    
    council_outputs = {
        "analyst": analyst_res,
        "creative": creative_res,
        "skeptic": skeptic_res
    }
    
    return council_outputs, final_synthesis
