"""
Tool: summarize_contract
--------------------------
Contract clause extraction using:
- Ollama + Mistral/LLaMA3 (free local LLM)
- regex-based fallback if Ollama is unavailable (100% free, no internet)
"""

import re
import json
import logging
import urllib.request

logger = logging.getLogger(__name__)


def _query_ollama(prompt: str, model: str = "mistral") -> str | None:
    """Query local Ollama instance (free, runs on your machine)."""
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,   # Deterministic for extraction tasks
            "num_predict": 1024
        }
    }).encode()

    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode())
            return data.get("response", "").strip()
    except Exception as e:
        logger.warning(f"Ollama unavailable ({e}). Falling back to regex extraction.")
        return None


def _regex_fallback_extraction(text: str, focus_areas: list[str]) -> dict:
    """
    Rule-based extraction as fallback when Ollama is not running.
    Finds common contract patterns using regex.
    """
    result = {}
    text_lower = text.lower()

    # Payment terms patterns
    if any(f in ["payment terms", "payment"] for f in focus_areas):
        payment_patterns = [
            r"net[-\s]?(\d+)",
            r"payment\s+(?:is\s+)?due\s+(?:within\s+)?(\d+)\s+days?",
            r"(\d+)%.*?(\d+)\s+days?",  # e.g. "2% 10 Net 30"
        ]
        found = []
        for pattern in payment_patterns:
            matches = re.findall(pattern, text_lower)
            if matches:
                found.append(f"Pattern found: {matches}")
        result["payment_terms"] = found if found else ["Not explicitly stated"]

    # Date/term patterns
    if any(f in ["expiry", "term", "duration"] for f in focus_areas):
        date_patterns = re.findall(
            r"(?:expires?|terminates?|effective|renewal)[^.]*?(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\w+ \d{1,2},?\s*\d{4})",
            text_lower
        )
        result["key_dates"] = date_patterns if date_patterns else ["No explicit dates found"]

    # Obligation patterns
    if any(f in ["obligations", "responsibilities"] for f in focus_areas):
        obligation_sentences = [
            sent.strip() for sent in re.split(r'[.!?]', text)
            if any(w in sent.lower() for w in ["shall", "must", "required to", "obligated"])
        ]
        result["obligations"] = obligation_sentences[:5] if obligation_sentences else ["No explicit obligations found"]

    # Risk/liability patterns
    if any(f in ["risk clauses", "liability", "penalties"] for f in focus_areas):
        risk_sentences = [
            sent.strip() for sent in re.split(r'[.!?]', text)
            if any(w in sent.lower() for w in [
                "liability", "penalty", "penalt", "indemnif", "risk", "breach",
                "default", "termination", "damages", "cap"
            ])
        ]
        result["risk_clauses"] = risk_sentences[:5] if risk_sentences else ["No explicit risk clauses found"]

    # Parties involved
    party_patterns = re.findall(
        r'"([A-Z][^"]*?)".*?(?:hereinafter|referred to as|the ")',
        text
    )
    result["parties"] = party_patterns[:4] if party_patterns else ["See document header"]

    return result


async def summarize_contract(
    contract_text: str,
    focus_areas: list[str] = None
) -> dict:
    """
    Extract and summarize key clauses from a financial contract.

    Args:
        contract_text: Full text of the contract
        focus_areas: List of areas to focus on

    Returns:
        Structured summary with key clauses extracted
    """
    if focus_areas is None:
        focus_areas = ["payment terms", "obligations", "risk clauses", "expiry"]

    if not contract_text or len(contract_text.strip()) < 50:
        return {"status": "error", "error": "Contract text too short or empty"}

    try:
        word_count = len(contract_text.split())
        char_count = len(contract_text)

        # Truncate if very long (Ollama context window limit)
        max_chars = 6000
        truncated = char_count > max_chars
        text_for_analysis = contract_text[:max_chars] if truncated else contract_text

        # Build structured extraction prompt
        focus_str = ", ".join(focus_areas)
        prompt = f"""You are a financial contract analyst. Extract and summarize the following from this contract.
Return your response as a valid JSON object with these keys: {focus_str.replace(" ", "_")}, parties, summary, red_flags.

For each key, provide a brief bullet-point list of the most important points found.
For red_flags, list any concerning clauses (e.g. auto-renewal traps, liability gaps, unusual penalties).

CONTRACT TEXT:
{text_for_analysis}

Respond ONLY with a valid JSON object, no markdown, no explanation:"""

        # Try Ollama first
        llm_response = _query_ollama(prompt)

        if llm_response:
            # Parse LLM JSON response
            try:
                # Strip markdown code blocks if present
                clean = re.sub(r"```json|```", "", llm_response).strip()
                extracted = json.loads(clean)
                method = "ollama_mistral"
            except json.JSONDecodeError:
                # LLM returned non-JSON text — wrap it
                extracted = {"summary": llm_response}
                method = "ollama_text_fallback"
        else:
            # Fallback: regex-based extraction (no LLM needed)
            extracted = _regex_fallback_extraction(contract_text, focus_areas)
            method = "regex_fallback"

        return {
            "status": "success",
            "extraction_method": method,
            "document_stats": {
                "word_count": word_count,
                "char_count": char_count,
                "truncated_for_analysis": truncated
            },
            "focus_areas_requested": focus_areas,
            "extracted_clauses": extracted,
            "usage_note": (
                "Full LLM extraction via Ollama"
                if "ollama" in method
                else "Regex fallback used. Start Ollama for better extraction: `ollama serve && ollama pull mistral`"
            )
        }

    except Exception as e:
        logger.error(f"summarize_contract error: {e}")
        return {"status": "error", "error": str(e)}
