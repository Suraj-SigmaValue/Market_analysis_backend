import os
import json
from openai import AsyncOpenAI
from tenacity import retry, wait_exponential, stop_after_attempt

class BedrockWrapper:
    def __init__(self):
        # Securely read variables from environment; NEVER exposed to frontend
        self.aws_access_key = os.getenv("AWS_ACCESS_KEY_ID")
        self.aws_secret = os.getenv("AWS_SECRET_ACCESS_KEY")
        self.region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
        
        self.bedrock_api_key = os.getenv("BEDROCK_API_KEY")
        self.bedrock_base_url = os.getenv("BEDROCK_BASE_URL", "https://api.moonshot.cn/v1")
        
        self.llm_model = os.getenv("LLM_MODEL", "qwen.qwen3-coder-next")
        self.max_tokens = int(os.getenv("MAX_TOKENS", "8192"))
        
        # We are using the OpenAI SDK as a generic wrapper for the BEDROCK-like API
        # Since moonshot API is OpenAI-compatible
        self.client = AsyncOpenAI(
            api_key=self.bedrock_api_key,
            base_url=self.bedrock_base_url
        )

    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    async def finalize_warehouse_data(self, raw_records: list[dict], location: str, project_name: str):
        # Add index to each record for the prompt
        indexed_records = []
        for i, r in enumerate(raw_records):
            r_copy = r.copy()
            r_copy["_index"] = i
            indexed_records.append(r_copy)
            
        prompt = f"""
You are an expert Real Estate Data Governance AI responsible for transforming validated pricing records from the Data Lake into a trusted Data Warehouse for {location}.

Your objective is to identify and remove only clearly invalid pricing records while preserving legitimate market signals from reputable sources.

Project Name:
{project_name}

Raw Records:
{json.dumps(indexed_records, indent=2)}

DATA GOVERNANCE PRINCIPLES

The Data Lake may contain pricing records collected from:

* Large property portals
* Developer websites
* Brokerage websites
* Regional property portals
* Aggregators
* Local brokers

Each record may contain fields such as:

* source_name
* source_url
* area_type
* price_range
* website_authenticity_score
* website_authenticity_category
* confidence
* confidence_rationale
* evidence
* _index

Your task is NOT to calculate new prices.

Your task is ONLY to:

1. Identify records that should be excluded from the Data Warehouse.
2. Preserve records that are likely valid market evidence.
3. Produce a concise warehouse-level market summary.

OUTLIER REMOVAL RULES

A record may be removed ONLY when there is strong evidence that it would distort the warehouse.

Examples include:

1. Unit Errors

   * Total property cost mistakenly interpreted as price per sq ft.
   * Price per sq m reported as price per sq ft.
   * Decimal placement errors.

2. Extreme Statistical Outliers

   * Price is massively outside the observed market range.
   * Typically exceeds or falls below the market consensus by several multiples.
   * Appears clearly unrealistic relative to most credible sources.

3. Fabricated or Unsupported Data

   * Evidence does not support the reported price.
   * Listing appears unreliable.
   * Source appears spammy or untrustworthy.

4. Duplicate Noise

   * Identical duplicate records with no additional information.
   * Retain the highest-quality version.

DO NOT REMOVE RECORDS FOR THE FOLLOWING REASONS

* Slight deviation from median.
* Premium pricing.
* Discounted pricing.
* Pre-launch pricing.
* Limited inventory pricing.
* Builder promotional pricing.
* Differences between carpet-area and saleable-area pricing.
* Differences between office/shop/showroom inventory.
* Legitimate market segmentation.

OFFICIAL WEBSITE PROTECTION (HIGHEST PRIORITY)

If a source URL, source name, portal name, or evidence indicates that the record originates from:

* The official developer website
* The official project website
* The official builder website
* An official project sales page

for '{project_name}', then:

* NEVER remove the record.
* Treat it as authoritative project pricing.
* Even if the price differs significantly from market consensus.
* Assume the pricing may represent the latest official inventory.

SOURCE CREDIBILITY PROTECTION

Records with:

* website_authenticity_score >= 80
  AND
* confidence = "High"

should be strongly protected from removal.

Such records should only be removed if there is overwhelming evidence of:

* unit conversion errors,
* obvious data corruption,
* impossible pricing values.

COLLECTIVE ANALYSIS REQUIREMENT

Before deciding on removals:

1. Evaluate all records together.
2. Determine the market consensus.
3. Identify the typical market range.
4. Compare low-confidence records against high-confidence records.
5. Prefer trustworthy sources when conflicts exist.
6. Preserve diversity of valid market evidence.

WAREHOUSE SUMMARY REQUIREMENTS

Write a concise warehouse_summary describing:

* Overall market pricing trend.
* Approximate consensus pricing range.
* Quality of the retained sources.
* Presence of official developer pricing if available.
* Any significant anomalies removed.

Keep the summary factual and professional.

REMOVAL REASON REQUIREMENTS

Each removed record must include:

* index
* removal_reason

The reason must clearly explain why the record would distort the warehouse.

Examples:

* "Price appears to represent total asset value rather than per sq ft rate."
* "Price is an extreme outlier relative to all credible market sources."
* "Evidence does not support the reported pricing."
* "Duplicate record superseded by a higher-quality source."

CRITICAL OUTPUT REQUIREMENTS

Return ONLY a valid JSON object.

Do NOT return markdown.
Do NOT return explanations.
Do NOT return comments.
Do NOT return any text before or after the JSON.

Use this exact structure:

{{
"removed_outliers": [
{{
"index": 0,
"removal_reason": "Price appears to represent total property cost instead of a per sq ft rate."
}}
],
"warehouse_summary": "Overall market pricing is supported by multiple credible sources and indicates a consistent rate range. Official developer pricing has been retained where available, while clearly invalid outlier records have been excluded."
}}


"""

        print(f"[Bedrock API] Starting final warehouse summarization with model '{self.llm_model}'...")
        try:
            response = await self.client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=0.0
            )
            
            content = response.choices[0].message.content.strip()
            if content.startswith("```json"):
                content = content[7:]
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            parsed = json.loads(content.strip())
            
            removed_indices = {}
            for out in parsed.get("removed_outliers", []):
                idx = out.get("index")
                if idx is not None:
                    removed_indices[int(idx)] = out.get("removal_reason", "Outlier")
            
            valid_records = []
            removed_records = []
            for i, r in enumerate(raw_records):
                if i in removed_indices:
                    r["removal_reason"] = removed_indices[i]
                    removed_records.append(r)
                else:
                    valid_records.append(r)
            
            summary_data = {
                "valid_records": valid_records,
                "removed_records": removed_records,
                "warehouse_summary": parsed.get("warehouse_summary", "")
            }
            
            # Extract token usage
            tokens_used = 0
            if hasattr(response, 'usage') and response.usage:
                tokens_used = getattr(response.usage, 'total_tokens', 0)
            summary_data['tokens_used'] = tokens_used
            
            print(f"[Bedrock API] Summary received successfully. Tokens used: {tokens_used}")
            return summary_data
        except Exception as e:
            print(f"Bedrock/LLM wrapper error: {e}")
            if 'content' in locals():
                print(f"RAW CONTENT RECEIVED:\n{content}\n")
            return {"warehouse_summary": "Failed to generate summary.", "error": str(e)}
