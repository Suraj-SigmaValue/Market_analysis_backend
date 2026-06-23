import os
import json
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import openai
import urllib.parse
from google import genai
from google.genai import types
from groq import Groq
from ddgs import DDGS
from prompts import get_market_analyst_prompt
from scoring_engine import apply_confidence_rules
from bedrock_service import BedrockWrapper

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = os.getenv("OPENAI_API_KEY")
if api_key:
    openai.api_key = api_key

gemini_api_key = os.getenv("GEMINI_API_KEY")
groq_api_key = os.getenv("Groq_API_Key")

class AnalyzeRequest(BaseModel):
    projectName: str
    location: str
    propertyType: str

class PricingRecord(BaseModel):
    portal: str
    area_type: str
    rate: str | None = None
    price_range: str
    evidence: str
    confidence: str
    source_url: str
    website_authenticity_score: int | None = None
    website_authenticity_category: str | None = None

class PricingIntelligence(BaseModel):
    project_name: str
    location: str
    openai_intelligence: list[PricingRecord]
    gemini_intelligence: list[PricingRecord]

class AnalyzeResponse(BaseModel):
    data: PricingIntelligence
    tokens_used: int | None = None
    estimated_cost: float | None = None

async def get_openai_pricing(project_name: str, location: str, property_type: str) -> tuple[list[dict], dict]:
    print(f"[OpenAI] Starting pricing search for project: {project_name} at {location}")
    if not openai.api_key:
        return [], {"tokens": 0, "cost": 0.0}

    base_prompt = get_market_analyst_prompt(project_name, location, property_type)
    
    tools = [
        {"type": "web_search_preview"}
    ]

    try:
        def run_openai():
            client = openai.OpenAI(api_key=openai.api_key)
            return client.responses.create(
                model="gpt-4o",
                instructions="You are a real estate Market analyst.",
                input=base_prompt,
                tools=tools
            )
        response = await asyncio.to_thread(run_openai)
        print(f"[OpenAI] Response : {response}")
    except Exception as e:
        print(f"OpenAI error: {e}")
        return [], {"tokens": 0, "cost": 0.0}
        
    try:
        content = response.output_text.strip()
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        data = json.loads(content)
        records = data.get("pricing_intelligence", [])
        print(f"[OpenAI] Completed search. Found {len(records)} records.")
        
        total_tokens = getattr(response.usage, "total_tokens", 0)
        cost = total_tokens * 10.0 / 1000000
        return records, {"tokens": total_tokens, "cost": round(cost, 4)}
    except Exception as e:
        print(f"OpenAI JSON parse error: {e}")
        return [], {"tokens": 0, "cost": 0.0}

# evaluate_portals_authenticity removed to route everything through Bedrock

async def score_records_with_4o_mini(records: list[dict], location: str) -> list[dict]:
    if not records or not openai.api_key:
        return records
    print(f"[4o-mini] Scoring {len(records)} valid records for Authenticity and Confidence...")
    
    prompt = f"""
    You are a Real Estate Data Governance and Valuation Quality Auditor for {location}.

Your task is to evaluate each validated pricing record and enrich it with source credibility and pricing confidence metrics.

Records to score:
{json.dumps(records, indent=2)}

SCORING METHODOLOGY

A. WEBSITE AUTHENTICITY SCORING

Assign a website_authenticity_score between 0 and 100 based on the reputation, trustworthiness, moderation quality, market recognition, and reliability of the source within {location}.

Use the following framework:

1. Top-Tier Portals (Score: 80-100)

   * Nationally or internationally recognized property portals.
   * Large inventory of listings.
   * Strong moderation and verification processes.
   * Widely trusted by buyers, sellers, brokers, lenders, and valuation professionals.

   Examples:

   * 99acres
   * Housing.com
   * MagicBricks
   * Zillow
   * Realtor.com
   * Redfin

   Category examples:

   * "Large property portal"
   * "National property marketplace"

2. Mid-Tier Portals (Score: 40-79)

   * Legitimate but potentially biased or less comprehensive sources.
   * Builder/developer websites.
   * Brokerage websites.
   * Regional portals.
   * Aggregator platforms.
   * Classified listing websites.

   Examples:

   * Developer websites
   * Square Yards
   * NoBroker
   * Brokerage firms
   * Regional property marketplaces

   Category examples:

   * "Developer website"
   * "Brokerage website"
   * "Regional property portal"
   * "Property aggregator"

3. Low-Tier Sources (Score: 0-39)

   * Small local broker websites.
   * Unmoderated forums.
   * Personal blogs.
   * Community discussion boards.
   * Sources with weak verification mechanisms.

   Category examples:

   * "Small broker"
   * "Local broker website"
   * "Forum"
   * "Blog"

B. CONFIDENCE EVALUATION

First calculate the market consensus using the median price derived from all provided records.

Confidence must be determined using BOTH:

1. Source credibility (website_authenticity_score)
2. Distance from market consensus

Weighting guidance:

* Source credibility ≈ 60%
* Market-consensus alignment ≈ 40%

Top-tier portals should generally receive higher confidence than lower-tier sources, even when prices differ slightly from the median.

HIGH CONFIDENCE

Assign "High" when:

* website_authenticity_score >= 80
  AND
* Price is reasonably aligned with market consensus (typically within ±15%)
  OR
* Multiple top-tier portals support similar pricing.

MEDIUM CONFIDENCE

Assign "Medium" when:

* website_authenticity_score is between 40 and 79
  OR
* Price deviates moderately from consensus (typically within ±25%)
  OR
* Source is a developer, broker, or regional portal.

LOW CONFIDENCE

Assign "Low" when:

* website_authenticity_score < 40
  OR
* Price is a significant outlier relative to market consensus (typically >25% deviation)
  OR
* Source credibility is weak and unsupported by other records.

C. CONFIDENCE RATIONALE

Provide a concise explanation referencing:

* Source reputation
* Relative position versus market consensus
* Whether the record appears supported or contradicted by other sources

Examples:

* "Price aligns closely with the market median and originates from a top-tier property portal."
* "Price is moderately above consensus but sourced from a reputable developer website."
* "Price is a significant outlier and comes from a low-credibility local broker source."

OUTPUT REQUIREMENTS

For EACH record, append the following fields:

* website_authenticity_score
* website_authenticity_category
* confidence
* confidence_rationale

Do NOT modify, remove, rename, reorder, or normalize any existing fields.

CRITICAL OUTPUT RULES

Return ONLY a valid JSON array.
Return the exact same records with the four new fields appended.
Do NOT include markdown.
Do NOT include explanations.
Do NOT include comments.
Do NOT include code fences.
Do NOT return any text before or after the JSON array.

"""

    def run_scoring():
        client = openai.OpenAI(api_key=openai.api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        return response.choices[0].message.content

    try:
        content = await asyncio.to_thread(run_scoring)
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        scored_records = json.loads(content.strip())
        print(f"[4o-mini] Successfully scored {len(scored_records)} records.")
        return scored_records
    except Exception as e:
        print(f"[4o-mini] Error during scoring: {e}")
        return records


async def get_groq_pricing(project_name: str, location: str, property_type: str) -> list[dict]:
    print(f"[Groq] Starting pricing search for project: {project_name} at {location}")
    if not groq_api_key:
        print("Warning: Groq_API_Key not set. Skipping Groq search.")
        return []

    prompt = get_market_analyst_prompt(project_name, location, property_type)
    
    def run_groq():
        # First, search DDGS
        query = f"{project_name} {location} {property_type} real estate price per sqft"
        try:
            results = DDGS().text(query, max_results=30)
            search_context = json.dumps(results, indent=2)
        except Exception as e:
            print(f"[Groq] DDGS Search failed: {e}")
            search_context = "No search results available."

        # Pass context to Groq
        groq_prompt = f"""
{prompt}

Here are the latest web search results for the project:
{search_context}

CRITICAL: Extract pricing data ONLY from these search results. Return ONLY the JSON object.
"""
        client = Groq(api_key=groq_api_key)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": groq_prompt}],
            temperature=0.0
        )
        return response.choices[0].message.content

    try:
        result_text = await asyncio.to_thread(run_groq)
        text = result_text.strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        
        data = json.loads(text)
        records = data.get("pricing_intelligence", [])
        print(f"[Groq] Completed search. Found {len(records)} records.")
        return records
    except Exception as e:
        print(f"Groq error: {e}")
        return []

# async def get_gemini_pricing(project_name: str, location: str, property_type: str) -> list[dict]:
    print(f"[Gemini] Starting pricing search for project: {project_name} at {location}")
    if not gemini_api_key:
        print("Warning: GEMINI_API_KEY not set. Skipping Gemini search.")
        return []
        
    client = genai.Client(api_key=gemini_api_key)
    prompt = get_market_analyst_prompt(project_name, location, property_type)
    
    config = types.GenerateContentConfig(
        tools=[{"google_search": {}}],
        temperature=0.0
    )
    
    def run_gemini():
        import time
        MAX_RETRIES = 5
        
        for attempt in range(MAX_RETRIES):
            try:
                response = client.models.generate_content(
                    model='gemma-4-31b-it',
                    contents=prompt,
                    config=config
                )
                return response.text
            except Exception as e:
                error_text = str(e)
                if "503" in error_text or "UNAVAILABLE" in error_text:
                    if attempt == MAX_RETRIES - 1:
                        raise
                    wait_time = 2 ** attempt
                    print(f"Gemini overloaded. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise
        
    try:
        result_text = await asyncio.to_thread(run_gemini)
        
        # Strip markdown if present
        text = result_text.strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        
        data = json.loads(text)
        records = data.get("pricing_intelligence", [])
        print(f"[Gemini] Completed search. Found {len(records)} records.")
        return records
    except Exception as e:
        print(f"Gemini error: {e}")
        return []

@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_market(req: AnalyzeRequest):
    print(f"\n--- [API] Received /api/analyze request for: {req.projectName} ---")
    try:
        print("[API] Launching OpenAI and Groq searches concurrently...")
        # Run both searches concurrently
        openai_task = asyncio.create_task(get_openai_pricing(req.projectName, req.location, req.propertyType))
        groq_task = asyncio.create_task(get_groq_pricing(req.projectName, req.location, req.propertyType))
        
        (openai_records, usage_stats), groq_records = await asyncio.gather(openai_task, groq_task)
        print("[API] Both concurrent searches finished.")
        
        # Authenticity scoring is now handled during Warehouse creation.
        print("[API] Enrichment and scoring skipped, will be handled during Warehouse creation.")
        
        intelligence = PricingIntelligence(
            project_name=req.projectName,
            location=req.location,
            openai_intelligence=openai_records,
            gemini_intelligence=groq_records  # Stored in gemini field for backward compatibility
        )
        
        # Save to local data lake
        os.makedirs("local_data_lake", exist_ok=True)
        filename = f"local_data_lake/{req.projectName.replace(' ', '_').lower()}_pricing.json"
        print(f"[API] Saving results to data lake: {filename}")
        with open(filename, "w", encoding="utf-8") as f:
            f.write(intelligence.model_dump_json(indent=4))
        
        print("[API] Successfully returning analyze response.\n")
        return AnalyzeResponse(
            data=intelligence,
            tokens_used=usage_stats.get("tokens", 0),
            estimated_cost=usage_stats.get("cost", 0.0)
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

class WarehouseResponse(BaseModel):
    valid_records: list[dict]
    removed_records: list[dict]
    warehouse_summary: str
    tokens_used: int = 0

@app.post("/api/create_warehouse", response_model=WarehouseResponse)
async def create_warehouse(data: PricingIntelligence):
    print(f"\n--- [API] Received /api/create_warehouse request for: {data.project_name} ---")
    try:
        # Combine records
        all_records = data.openai_intelligence + data.gemini_intelligence
        print(f"[API] Aggregated {len(all_records)} total records from Data Lake.")
        
        # Call bedrock wrapper for outlier removal and summarization
        print("[API] Invoking Bedrock Service for data warehouse builder (Outliers & Summary)...")
        dict_records = [r.model_dump() for r in all_records]
        wrapper = BedrockWrapper()
        summary_obj = await wrapper.finalize_warehouse_data(dict_records, data.location, data.project_name)
        
        valid = summary_obj.get("valid_records", [])
        removed = summary_obj.get("removed_records", [])
        
        # Pass valid records to 4o-mini for Scoring
        if valid:
            valid = await score_records_with_4o_mini(valid, data.location)
        
        # Extract summary text
        summary_text = summary_obj.get("warehouse_summary") if isinstance(summary_obj, dict) else str(summary_obj)
        
        # Simple Audit Log
        audit_entry = {
            "timestamp": __import__("datetime").datetime.now().isoformat(),
            "project_name": data.project_name,
            "action": "CREATE_WAREHOUSE",
            "records_promoted": len(valid),
            "records_removed": len(removed)
        }
        os.makedirs("audit_logs", exist_ok=True)
        with open("audit_logs/warehouse_promotions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(audit_entry) + "\n")
        print(f"[API] Audit log saved. Successfully returning WarehouseResponse.\n")
        
        return WarehouseResponse(
            valid_records=valid,
            removed_records=removed,
            warehouse_summary=summary_text or "No summary provided.",
            tokens_used=summary_obj.get("tokens_used", 0)
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
