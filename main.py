import os
import json
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from ddgs import DDGS
# pyrefly: ignore [missing-import]
import openai
import httpx

# from services import geocode_location, fetch_nearby_amenities

load_dotenv()

app = FastAPI()

# Configure CORS so the Next.js frontend can connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure OpenAI
api_key = os.getenv("OPENAI_API_KEY")
if api_key:
    openai.api_key = api_key

class AnalyzeRequest(BaseModel):
    projectName: str
    location: str

class Amenity(BaseModel):
    name: str
    type: str
    distance: float

class EnrichedData(BaseModel):
    employment_hubs: str
    road_connectivity: str
    amenities: str
    economic_growth: str
    demand_supply: str
    upcoming_infrastructure: str
    ongoing_projects: str
    extracted_rates: str
    comparable_evidence: str
    raw_urls_and_listings: list[str]

class DataLake(BaseModel):
    projectName: str
    location: str
    lat: float
    lon: float
    amenities: list[Amenity]
    enrichedData: EnrichedData

class AnalyzeResponse(BaseModel):
    dataLake: DataLake
    summary: str
    tokens_used: int | None = None
    estimated_cost: float | None = None

async def check_url_valid(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.head(url, follow_redirects=True)
            return response.status_code < 400
    except Exception:
        return False

def _run_ddg_search(queries: list[str]) -> list[str]:
    results = set()
    try:
        with DDGS() as ddgs:
            for query in queries:
                for r in ddgs.text(query, max_results=15):
                    results.add(r['href'])
    except Exception as e:
        print(f"DDG Search Error: {e}")
    return list(results)

async def fetch_real_urls(project_name: str, location: str) -> list[str]:
    queries = [
        f"{project_name} {location} real estate property",
        f"{project_name} {location} pricing floor plan",
        f"{project_name} {location} reviews location advantage",
        f"{project_name} {location} construction update",
        f"{project_name} {location} official website RERA",
        f"{project_name} {location} apartments flats for sale"
    ]
    raw_urls = await asyncio.to_thread(_run_ddg_search, queries)
    
    # Validate the URLs concurrently
    async def validate(url):
        is_valid = await check_url_valid(url)
        return url if is_valid else None
        
    tasks = [validate(url) for url in raw_urls]
    results = await asyncio.gather(*tasks)
    return [url for url in results if url is not None]

async def _tool_web_search(query: str) -> str:
    print(f"Tool executing search for: {query}")
    try:
        def do_search():
            from ddgs import DDGS
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=10))
                
        raw_results = await asyncio.to_thread(do_search)
        
        async def validate_result(r):
            if 'href' in r:
                is_valid = await check_url_valid(r['href'])
                if is_valid:
                    return {
                        "title": r.get("title", ""),
                        "href": r.get("href", ""),
                        "body": r.get("body", "")
                    }
            return None
            
        tasks = [validate_result(r) for r in raw_results]
        results = await asyncio.gather(*tasks)
        valid_results = [r for r in results if r is not None]
        
        return json.dumps(valid_results)
    except Exception as e:
        return json.dumps({"error": str(e)})

async def get_openai_enrichment(project_name: str, location: str, max_retries: int = 3) -> tuple[EnrichedData, dict]:
    
    # Fire off live web search in the background concurrently
    search_task = asyncio.create_task(fetch_real_urls(project_name, location))

    base_prompt = f"""
You are a real estate data extraction and market intelligence web tool.

Provide market intelligence for: {project_name} at {location}.

Use verified and authoritative sources wherever possible.

IMPORTANT RULES:

1. DO NOT use markdown hyperlinks anywhere in the response.
2. DO NOT embed URLs inside descriptive text fields.

METRO REQUIREMENTS:

Whenever metro connectivity is available, explicitly mention:

* Metro station name
* Distance from subject project/location
* Metro line name (if available)
* Existing or upcoming status

DISTANCE REQUIREMENTS:

Wherever possible provide:

* Distance in km
* Approximate travel time
* Connectivity relevance

PROPERTY RATE REQUIREMENTS:

Wherever available:

* Mention quoted rates
* Unit configuration
* Carpet area / built-up area
* Source platform
* Date if available

COMPARABLE EVIDENCE REQUIREMENTS:

Include:

* Nearby project names
* Quoted rates
* Configuration
* Source
* Distance from subject project

RETURN ONLY A VALID JSON OBJECT.

The JSON must contain EXACTLY the following keys:
""" + """
{
"employment_hubs": "EXTENSIVE and comprehensive details on Employment hubs / IT Parks, SEZs, Industrial Parks, Business Districts, major employers, distances, travel times, workforce concentration and impact on housing demand specifically for the asked project. Do not restrict length. Plain text.",

"road_connectivity": "EXTENSIVE and comprehensive details on Road connectivity, highways, expressways, arterial roads, ring roads, railway connectivity, airport connectivity, travel times, distances and accessibility advantages specifically for the asked project. Do not restrict length. Plain text.",

"amenities": "EXTENSIVE and comprehensive details on Highways/metro/schools/hospital/malls and others, retail hubs, entertainment destinations, hotels, recreation, civic amenities and social infrastructure specifically for the asked project. MUST INCLUDE METRO STATION NAME AND DISTANCE. Do not restrict length. Plain text.",

"economic_growth": "EXTENSIVE and comprehensive details on Economic & Job Growth, employment growth, commercial expansion, industrial development, government initiatives, investment inflows, office absorption, job creation statistics specifically for the asked project. Include all available numbers and statistics. Plain text.",

"demand_supply": "EXTENSIVE and comprehensive details on Demand vs supply, inventory levels, absorption trends, launches, unsold inventory, rental demand, capital appreciation trends, buyer segments, investor activity and market balance specifically for the asked project. Include statistics wherever available. Plain text.",

"upcoming_infrastructure": "EXTENSIVE and comprehensive details on Existing & upcoming Physical & Social Infrastructure, Projects, connectivity improvements, metro expansions, highways, flyovers, rail projects, airports, logistics parks. Include project status, timelines and expected impact specifically for the asked project. Plain text.",

"ongoing_projects": "EXTENSIVE and comprehensive details on Ongoing & upcoming projects, residential, commercial and mixed-use projects in the micro-market. Include developer names, scale, positioning, status and market impact specifically for the asked project. Plain text.",

"extracted_rates": "EXTENSIVE and comprehensive details on extracted rates for the subject project from all available sources. Include unit types, area, quoted rates, per sq ft rates, source platform and any historical pricing information. Retain all numbers. Plain text.",

"comparable_evidence": "EXTENSIVE and comprehensive details on comparable projects, resale listings, primary listings, transaction evidence, nearby project pricing, rental evidence and market benchmarks. Retain all numbers. Plain text."
}
""" + f"""
ADDITIONAL INSTRUCTIONS:

* Populate EVERY field.
* Do not leave sections empty.
* Extract maximum possible information.
* Retain all numerical values, rates, distances, statistics and timelines.
* Return ONLY the JSON object and no additional commentary.
* Do not truncate information due to length.
* Build the most comprehensive possible real-estate data lake record for the project and location.

    """
    
    tools = [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Searches the web to find up-to-date real estate project details. Returns a list of search results including title, URL (href), and a snippet of the page body. Use this to verify details like prices, amenities, connectivity, etc.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to execute (e.g. 'Adiamville Pune floor plan pricing')."
                        }
                    },
                    "required": ["query"]
                }
            }
        }
    ]

    for attempt in range(max_retries):
        messages = [{"role": "user", "content": base_prompt}]
        
        is_tool_call = True
        tool_iterations = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        
        while is_tool_call and tool_iterations < 10:
            tool_iterations += 1
            response = openai.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                tools=tools,
                tool_choice="auto",
                response_format={ "type": "json_object" },
                max_tokens=16384
            )
            
            if response.usage:
                total_prompt_tokens += response.usage.prompt_tokens
                total_completion_tokens += response.usage.completion_tokens
                
            message = response.choices[0].message
            if message.tool_calls:
                messages.append(message)
                for tool_call in message.tool_calls:
                    if tool_call.function.name == "web_search":
                        try:
                            args = json.loads(tool_call.function.arguments)
                            query = args.get("query", "")
                            tool_result = await _tool_web_search(query)
                        except Exception as e:
                            tool_result = json.dumps({"error": str(e)})
                            
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": tool_call.function.name,
                            "content": tool_result
                        })
            else:
                is_tool_call = False
        
        try:
            content = json.loads(message.content)
            
            # Validation: Check if any key is empty or N/A
            is_valid = True
            for key in ["employment_hubs", "road_connectivity", "amenities", "economic_growth", "demand_supply", "upcoming_infrastructure", "ongoing_projects", "extracted_rates", "comparable_evidence"]:
                val = content.get(key, "")
                if not val or val == "N/A" or len(val) < 10:
                    is_valid = False
                    break
            
            # Wait for real live URLs to finish
            real_urls = await search_task
            
            if is_valid or attempt == max_retries - 1:
                prompt_tokens = total_prompt_tokens
                completion_tokens = total_completion_tokens
                tokens = prompt_tokens + completion_tokens
                
                # gpt-4o pricing: $5.00 / 1M input, $15.00 / 1M output
                cost = (prompt_tokens * 5.0 / 1000000) + (completion_tokens * 15.0 / 1000000)
                
                enriched_data = EnrichedData(
                    employment_hubs=content.get("employment_hubs", "Information not found."),
                    road_connectivity=content.get("road_connectivity", "Information not found."),
                    amenities=content.get("amenities", "Information not found."),
                    economic_growth=content.get("economic_growth", "Information not found."),
                    demand_supply=content.get("demand_supply", "Information not found."),
                    upcoming_infrastructure=content.get("upcoming_infrastructure", "Information not found."),
                    ongoing_projects=content.get("ongoing_projects", "Information not found."),
                    extracted_rates=content.get("extracted_rates", "Information not found."),
                    comparable_evidence=content.get("comparable_evidence", "Information not found."),
                    raw_urls_and_listings=real_urls
                )
                return enriched_data, {"tokens": tokens, "cost": round(cost, 4)}
                
            # If invalid, the loop will retry
            base_prompt += "\n\nWARNING: Your previous response was missing data in one or more fields. Please ensure EVERY field is populated."
            
        except json.JSONDecodeError:
            if attempt == max_retries - 1:
                raise

@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_market(req: AnalyzeRequest):
    try:
        # 1. Geocode
        # lat, lon = await geocode_location(req.location)
        lat, lon = 0.0, 0.0
        
        # 2. Fetch Amenities (OSM)
        # amenities_raw = await fetch_nearby_amenities(lat, lon)
        # amenities = [Amenity(**a) for a in amenities_raw]
        amenities = []
        
        # 3. Fetch OpenAI Enrichment (Web Tool simulation)
        if not openai.api_key:
            raise HTTPException(status_code=500, detail="OpenAI API key not configured")
            
        enriched_data, usage_stats = await get_openai_enrichment(req.projectName, req.location)
        
        data_lake = DataLake(
            projectName=req.projectName,
            location=req.location,
            lat=lat,
            lon=lon,
            amenities=amenities,
            enrichedData=enriched_data
        )
        
        # 4. Save Data Lake locally
        os.makedirs("local_data_lake", exist_ok=True)
        filename = f"local_data_lake/{req.projectName.replace(' ', '_').lower()}_data.json"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(data_lake.model_dump_json(indent=4))
        
        # 5. Summary generation
        summary_prompt = f"""
        You are a real estate expert. Please provide a concise, high-level summary (2-3 paragraphs) of the following market intelligence data for {req.projectName} at {req.location}.
        Highlight the key selling points, connectivity advantages, and overall market sentiment based on the data provided.
        
        Data:
        {data_lake.model_dump_json()}
        """
        
        summary_response = await asyncio.to_thread(
            openai.chat.completions.create,
            model="gpt-4o",
            messages=[{"role": "user", "content": summary_prompt}],
            max_tokens=800
        )
        summary = summary_response.choices[0].message.content
        return AnalyzeResponse(
            dataLake=data_lake,
            summary=summary,
            tokens_used=usage_stats["tokens"],
            estimated_cost=usage_stats["cost"]
        )

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

