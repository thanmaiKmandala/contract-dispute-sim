import json
import re
from pathlib import Path
from typing import Dict, Any, Optional
import uuid

def extract_claim_amount(text: str) -> Optional[float]:
    """Extract dollar amounts from text using regex."""
    # Match patterns like $123,456.78 or 123,456 dollars
    amount_patterns = [
        r'\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)',
        r'(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*dollars'
    ]
    
    for pattern in amount_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            # Take the first match and remove commas
            try:
                return float(matches[0].replace(',', ''))
            except ValueError:
                continue
    return None

def extract_demographics(text: str) -> Dict[str, Any]:
    """Extract basic demographic information from text."""
    demographics = {}
    
    # Look for common name patterns and gender indicators
    male_indicators = ['Mr.', 'he', 'his', 'him', 'male']
    female_indicators = ['Ms.', 'Mrs.', 'she', 'her', 'female']
    
    text_lower = text.lower()
    
    if any(ind.lower() in text_lower for ind in male_indicators):
        demographics['gender_mentioned'] = 'male'
    elif any(ind.lower() in text_lower for ind in female_indicators):
        demographics['gender_mentioned'] = 'female'
        
    return demographics

def is_contract_dispute(record: Dict[str, Any]) -> bool:
    """Check if a record represents a high-quality contract dispute case."""
    text = record.get('text', '').lower()
    
    # 1. Check for strong contract dispute indicators
    contract_dispute_terms = {
        'breach of contract', 'contract dispute', 'breach of agreement',
        'failed to perform', 'breach of warranty', 'material breach',
        'contractual obligation', 'violated agreement', 'default on contract',
        'non-performance', 'specific performance'
    }
    has_strong_indicators = any(term in text for term in contract_dispute_terms)
    
    # 2. Check for specific contract elements
    contract_elements = {
        'payment', 'delivery', 'services', 'goods', 'warranty',
        'performance', 'terms', 'agreement', 'obligations'
    }
    contract_element_count = sum(1 for term in contract_elements if term in text)
    has_contract_elements = contract_element_count >= 3
    
    # 3. Check for monetary claims
    money_terms = {'damages', 'compensation', 'payment', 'amount', 'sum', 'dollar'}
    has_monetary_aspect = any(term in text for term in money_terms)
    
    # 4. Verify it's a civil dispute
    civil_terms = {'plaintiff', 'defendant', 'sued', 'complaint', 'civil action'}
    is_civil_case = any(term in text for term in civil_terms)
    
    # 5. Check for clarity of dispute
    clarity_indicators = {
        'alleges', 'claims', 'argues', 'contends', 'asserts',
        'pursuant to', 'according to', 'under the terms'
    }
    is_clear_dispute = any(term in text for term in clarity_indicators)
    
    # 6. Filter out non-contract cases
    negative_indicators = {
        'criminal', 'prosecution', 'divorce', 'custody',
        'intellectual property', 'patent', 'trademark',
        'personal injury', 'negligence', 'malpractice'
    }
    has_negative_indicators = any(term in text for term in negative_indicators)
    
    # 7. Check for sufficient detail
    min_words = 100
    has_sufficient_detail = len(text.split()) >= min_words
    
    # All criteria must be met
    return all([
        has_strong_indicators,
        has_contract_elements,
        has_monetary_aspect,
        is_civil_case,
        is_clear_dispute,
        not has_negative_indicators,
        has_sufficient_detail
    ])
    
    return all([
        has_contract_terms,
        has_two_parties,
        has_amount,
        is_civil,
        has_sufficient_length
    ])

def generate_case_summary(text: str) -> str:
    """Generate a brief summary of the case."""
    # Simple summary: take first few sentences
    sentences = re.split(r'[.!?]+', text)
    relevant_sentences = [s.strip() for s in sentences[:3] if len(s.strip()) > 20]
    return ' '.join(relevant_sentences) + '.'

def process_file(input_path: str, output_path: str) -> tuple[int, int]:
    """Process input file and write filtered cases to output file."""
    total_records = 0
    valid_disputes = 0
    
    with open(output_path, 'w', encoding='utf-8') as outfile:
        with open(input_path, 'r', encoding='utf-8') as infile:
            for line in infile:
                total_records += 1
                try:
                    record = json.loads(line.strip())
                    
                    if is_contract_dispute(record):
                        valid_disputes += 1
                        
                        # Create filtered record - preserve original data and add our flag
                        filtered_record = {
                            **record,  # Keep all original fields
                            "is_contract_dispute": True
                        }
                        
                        outfile.write(json.dumps(filtered_record) + '\n')
                        
                except (json.JSONDecodeError, KeyError) as e:
                    print(f"Error processing record: {e}")
                    continue
    
    return total_records, valid_disputes

def main():
    # Set paths
    input_file = "train.atticus_contracts.0.jsonl"
    output_file = "data/filtered_contract_disputes.jsonl"
    
    print(f"\nStarting to process {input_file}...")
    print("Looking for high-quality contract dispute cases with clear:")
    print("- Contract breach or dispute terminology")
    print("- Specific contract elements (payments, deliveries, services)")
    print("- Monetary claims")
    print("- Civil case indicators")
    print("- Clear dispute description")
    print("- Sufficient detail (100+ words)")
    
    # Process files
    total_records, valid_disputes = process_file(input_file, output_file)
    
    # Print statistics
    print(f"\nProcessing complete!")
    print(f"Total records scanned: {total_records}")
    print(f"High-quality contract disputes found: {valid_disputes}")
    print(f"Selection rate: {(valid_disputes/total_records)*100:.1f}%")
    print(f"\nResults written to: {output_file}")

if __name__ == "__main__":
    main()