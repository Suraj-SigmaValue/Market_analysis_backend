import statistics
import re

def extract_rate(price_str: str) -> float:
    """Extracts a numerical rate from a string like '₹15,000 - ₹18,000' or '15000'."""
    if not price_str:
        return 0.0
    
    # Remove commas
    s = price_str.replace(',', '')
    # Find all numbers
    numbers = re.findall(r'\d+', s)
    if not numbers:
        return 0.0
        
    # If range, take average
    nums = [float(n) for n in numbers]
    if len(nums) > 1:
        return sum(nums) / len(nums)
    return nums[0]

def apply_confidence_rules(records: list[dict]) -> tuple[list[dict], list[dict]]:
    valid_records = []
    removed_records = []
    
    print(f"[Scoring Engine] Applying confidence rules to {len(records)} records...")
    
    if not records:
        print("[Scoring Engine] No records found. Skipping.")
        return valid_records, removed_records
        
    # Extract numerical rates
    rates = []
    for r in records:
        rate_val = extract_rate(r.get('price_range', ''))
        if rate_val > 0:
            rates.append(rate_val)
            r['_numerical_rate'] = rate_val
        else:
            r['_numerical_rate'] = 0.0
            
    if len(rates) < 3:
        # Not enough data for robust outlier math, just pass through
        for r in records:
            if r.get('_numerical_rate', 0) > 0:
                valid_records.append(r)
            else:
                r['removal_reason'] = "No valid rate found"
                removed_records.append(r)
        print(f"[Scoring Engine] Not enough records for IQR math. Passed {len(valid_records)} through as-is.")
        return valid_records, removed_records
        
    rates.sort()
    
    # IQR calculation
    q1 = statistics.quantiles(rates, n=4)[0]
    q3 = statistics.quantiles(rates, n=4)[-1]
    iqr = q3 - q1
    
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    median = statistics.median(rates)
    
    print(f"[Scoring Engine] IQR thresholds calculated: Lower {lower_bound:.0f}, Upper {upper_bound:.0f}, Median {median:.0f}")
    
    for r in records:
        rate = r.get('_numerical_rate', 0)
        
        if rate == 0:
            r['removal_reason'] = "No valid rate found"
            removed_records.append(r)
            continue
            
        # Outlier removal
        if rate < lower_bound or rate > upper_bound:
            r['removal_reason'] = f"Flagged as extreme outlier. Rate {rate} is outside acceptable range [{lower_bound:.0f}, {upper_bound:.0f}]. Median is {median:.0f}."
            removed_records.append(r)
            continue
            
        # Confidence logic based on proximity
        distance_pct = abs(rate - median) / median if median > 0 else 0
        
        if distance_pct <= 0.10:
            r['confidence'] = "High"
            r['confidence_rationale'] = "High proximity to the median cluster."
        elif distance_pct <= 0.25:
            r['confidence'] = "Medium"
            r['confidence_rationale'] = "Moderate proximity to the median cluster."
        else:
            r['confidence'] = "Low"
            r['confidence_rationale'] = "Significant deviation from the median cluster."
            
        valid_records.append(r)
        
    print(f"[Scoring Engine] Completed: {len(valid_records)} valid, {len(removed_records)} removed as outliers/invalid.")
    return valid_records, removed_records
