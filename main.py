import os
import json
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import openai
from google import genai
from google.genai import types
from prompts import get_market_analyst_prompt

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
        
        total_tokens = getattr(response.usage, "total_tokens", 0)
        cost = total_tokens * 10.0 / 1000000
        return records, {"tokens": total_tokens, "cost": round(cost, 4)}
    except Exception as e:
        print(f"OpenAI JSON parse error: {e}")
        return [], {"tokens": 0, "cost": 0.0}

async def get_gemini_pricing(project_name: str, location: str, property_type: str) -> list[dict]:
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
        response = client.models.generate_content(
            model='gemma-4-31b-it',
            contents=prompt,
            config=config
        )
        return response.text
        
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
        return data.get("pricing_intelligence", [])
    except Exception as e:
        print(f"Gemini error: {e}")
        return []

@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_market(req: AnalyzeRequest):
    try:
        # Run both searches concurrently
        openai_task = asyncio.create_task(get_openai_pricing(req.projectName, req.location, req.propertyType))
        gemini_task = asyncio.create_task(get_gemini_pricing(req.projectName, req.location, req.propertyType))
        
        (openai_records, usage_stats), gemini_records = await asyncio.gather(openai_task, gemini_task)
        
        intelligence = PricingIntelligence(
            project_name=req.projectName,
            location=req.location,
            openai_intelligence=openai_records,
            gemini_intelligence=gemini_records
        )
        
        # Save to local data lake
        os.makedirs("local_data_lake", exist_ok=True)
        filename = f"local_data_lake/{req.projectName.replace(' ', '_').lower()}_pricing.json"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(intelligence.model_dump_json(indent=4))
        
        return AnalyzeResponse(
            data=intelligence,
            tokens_used=usage_stats.get("tokens", 0),
            estimated_cost=usage_stats.get("cost", 0.0)
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
