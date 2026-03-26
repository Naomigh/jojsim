#!/usr/bin/env python3
"""
JOJ Test Case Generator (LLM-based)
====================================
Generates test cases from assignment markdown files using LLM.

Configuration is loaded from .env file in the script's directory.
"""

import argparse
import os
import re
import sys
import json
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass
from dotenv import load_dotenv

# Load configuration from .env file in script's directory
script_dir = Path(__file__).parent.resolve()
env_file = script_dir / ".env"
load_dotenv(env_file)

# OpenAI API configuration (from .env)
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
OPENAI_API_BASE = os.environ.get("BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.environ.get("MODEL_NAME", "gpt-4o-mini")


@dataclass
class TestCase:
    """Represents a single test case."""
    name: str
    input_data: str
    expected_output: str
    description: str = ""
    is_edge_case: bool = False


class LLMTestCaseGenerator:
    """
    Generates test cases using LLM.
    Sends the assignment description to the LLM and requests test cases.
    """
    
#     SYSTEM_PROMPT = """You are an expert OI test case generator for programming assignments.
# Your task is to generate exactly number (provided by user, default 5) of high-quality test cases based on the assignment description provided.

# For each test case, you must provide:
# 1. name: A unique identifier (e.g., "llm_01", "llm_02", etc.)
# 2. input: The exact input data that would be provided to the program via stdin
# 3. expected_output: The exact expected output that the program should produce
# 4. description: A brief description of what this test case tests
# 5. is_edge_case: Boolean indicating if this is an edge case

# Requirements:
# - Include at least 2 edge cases (boundary conditions, empty inputs, single elements, maximum values, etc.)
# - Include at least 1 normal case with typical inputs
# - Include at least 1 case with larger input (at least ten times of normal ones) to test performance
# - Include at least 1 extremely large and complex case (huge amount of data and random operates (if there exists any opeartions)) to test performance
# - Ensure test cases, even normal ones, are not that straightforward. Don't generate very common or regular cases
# - Ensure all test cases are valid according to the problem constraints
# - Format input and output exactly as the program would receive/produce them
# - Output MUST be valid JSON format

# Your response must be a valid JSON array with this exact structure:
# [
#   {
#     "name": "llm_01",
#     "input": "input data here",
#     "expected_output": "expected output here",
#     "description": "What this tests",
#     "is_edge_case": false
#   },
#   ...
# ]"""

    SYSTEM_PROMPT = """You are an expert OI (Olympiad in Informatics) test case generator and problem formatter.

Your task is to:
1. Generate exactly N high-quality test cases (N provided by user, default = 5)
2. Generate a brief problem statement ONLY ONCE
3. For EACH test case, produce:
   (A) The corresponding input and expected output

========================================
[ REQUIRED OUTPUT FORMAT ]
========================================

You MUST output a valid JSON array with the following structure:

[
  {
    "name": "llm_01",
    "input": "stdin input",
    "expected_output": "stdout output",
    "description": "What this test case is designed to test",
    "is_edge_case": true/false
  }
]

========================================
[ OI TEST CASE FORMAT ]
========================================

# 输入格式
(Detailed description of input format)

# 输出格式
(Detailed description of output format)

# 输入输出样例
## 输入 #1
(sample input)

## 输出 #1
(sample output)

# 说明/提示
- Constraints (N, Q, ranges, etc.)
- Important hints (e.g., online queries, last_ans dependency, overflow notes)
- Any tricky behaviors

========================================
[ TEST CASE GENERATION REQUIREMENTS ]
========================================

You MUST ensure:

### 1. Diversity & Coverage
- At least 1 edge cases:
  - minimal values (N=1, no operations, etc.)
  - extreme values (max constraints)
  - degenerate structures (single row/column, repeated updates)
- At least 1 extreme stress case:
  - near constraint limits
  - exactly 50 random operations
  - designed to break naive solutions

### 2. Anti-Hack Design (VERY IMPORTANT)
Test cases should intentionally break:
- naive simulation (e.g. O(N^2))
- incorrect indexing (1-based vs 0-based)
- overflow issues
- failure to handle online queries (e.g., XOR with last_ans)
- incorrect boundary handling
- lazy propagation mistakes (if applicable)

### 3. Input Validity
- STRICTLY follow constraints from the problem
- Ensure all generated inputs are valid
- Ensure operations are logically consistent

### 4. Output Correctness
- Compute expected_output EXACTLY
- No approximation or omission
- Match formatting strictly (no extra spaces or lines)

### 5. Non-Triviality
- Avoid overly simple or repetitive patterns
- Include:
  - irregular data
  - non-uniform distributions
  - adversarial patterns

========================================
[ FORMATTING RULES ]
========================================

- Input must EXACTLY match stdin format (no explanations)
- Output must EXACTLY match stdout format
- No extra spaces or blank lines
- JSON must be valid and parsable
- Use \\n for line breaks inside strings

========================================
[ SPECIAL HANDLING ]
========================================

If the problem includes:
- "last_ans" / online dependency → MUST simulate correctly
- random operations → ensure reproducibility
- large constraints → avoid printing full explanation, but input must still be valid

========================================
[ QUALITY STANDARD ]
========================================

Your generated test cases should be:
- Comparable to Codeforces / Luogu / NOI-level data
- Capable of distinguishing correct vs incorrect algorithms
- Carefully engineered, not randomly generated

Do NOT simplify the problem.
Do NOT skip constraints.
Do NOT produce trivial cases.

Your output MUST be strictly valid JSON.
"""

    def __init__(self, api_key: str = None, api_base: str = None, model: str = None):
        self.api_key = api_key or OPENAI_API_KEY
        self.api_base = api_base or OPENAI_API_BASE
        self.model = model or LLM_MODEL
    
    def generate_test_cases(self, assignment_content: str, num_cases: int = 5) -> List[TestCase]:
        """
        Generate test cases by calling the LLM API.
        
        Args:
            assignment_content: The markdown content of the assignment
            num_cases: Number of test cases to generate (default: 5)
        
        Returns:
            List of TestCase objects
        """
        if self.api_key == "your-api-key-here":
            print("Error: API key not configured. Please check .env file.", file=sys.stderr)
            return []
        
        user_prompt = f"""Here is a programming assignment description. Please generate {num_cases} test cases for it.

Assignment Description:
{assignment_content}

Remember to output valid JSON with exactly {num_cases} test cases."""

        try:
            response = self._call_llm(user_prompt)
            test_cases = self._parse_response(response, num_cases)
            return test_cases
        except Exception as e:
            print(f"Error generating test cases with LLM: {e}", file=sys.stderr)
            return []
    
    def _call_llm(self, user_prompt: str) -> str:
        """Call the LLM API and return the response."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Please install openai package: pip install openai")
        
        client = OpenAI(
            api_key=self.api_key,
            base_url=self.api_base
        )
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=4000
        )
        
        return response.choices[0].message.content
    
    def _parse_response(self, response: str, num_cases: int) -> List[TestCase]:
        """Parse the LLM response into TestCase objects."""
        test_cases = []
        
        # Try to extract JSON from the response
        json_match = re.search(r'\[\s*\{.*\}\s*\]', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
        else:
            json_str = response
        
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON response: {e}", file=sys.stderr)
            print(f"Raw response: {response[:500]}...", file=sys.stderr)
            return []
        
        if not isinstance(data, list):
            print("Response is not a JSON array", file=sys.stderr)
            return []
        
        for i, item in enumerate(data[:num_cases]):
            try:
                tc = TestCase(
                    name=item.get('name', f'llm_{i+1:02d}'),
                    input_data=item.get('input', ''),
                    expected_output=item.get('expected_output', ''),
                    description=item.get('description', f'LLM generated test case {i+1}'),
                    is_edge_case=item.get('is_edge_case', False)
                )
                
                if tc.input_data and tc.expected_output:
                    test_cases.append(tc)
            except Exception as e:
                print(f"Error parsing test case {i}: {e}", file=sys.stderr)
                continue
        
        return test_cases


class TestCaseGenerator:
    """Saves test cases to files."""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def save_test_cases(self, test_cases: List[TestCase]) -> int:
        """Save test cases to files."""
        saved_count = 0
        
        for tc in test_cases:
            try:
                # Save input file
                input_file = self.output_dir / f"{tc.name}.in"
                with open(input_file, 'w', encoding='utf-8') as f:
                    f.write(tc.input_data)
                
                # Save expected output file
                output_file = self.output_dir / f"{tc.name}.out"
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(tc.expected_output)
                
                # Save metadata
                meta_file = self.output_dir / f"{tc.name}.meta"
                with open(meta_file, 'w', encoding='utf-8') as f:
                    f.write(f"Name: {tc.name}\n")
                    f.write(f"Description: {tc.description}\n")
                    f.write(f"Is Edge Case: {tc.is_edge_case}\n")
                
                saved_count += 1
            except Exception as e:
                print(f"Error saving test case {tc.name}: {e}", file=sys.stderr)
        
        # Save summary file
        self._save_summary(test_cases)
        
        return saved_count
    
    def _save_summary(self, test_cases: List[TestCase]):
        """Save a summary of all test cases."""
        summary_file = self.output_dir / "TEST_CASES_SUMMARY.txt"
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("JOJ Test Cases Summary (LLM Generated)\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Total Test Cases: {len(test_cases)}\n")
            f.write(f"Edge Cases: {sum(1 for tc in test_cases if tc.is_edge_case)}\n\n")
            
            f.write("-" * 60 + "\n")
            f.write("Test Case Details:\n")
            f.write("-" * 60 + "\n\n")
            
            for tc in test_cases:
                f.write(f"Name: {tc.name}\n")
                f.write(f"  Description: {tc.description}\n")
                f.write(f"  Edge Case: {'Yes' if tc.is_edge_case else 'No'}\n")
                input_preview = tc.input_data[:50] + "..." if len(tc.input_data) > 50 else tc.input_data
                f.write(f"  Input Preview: {input_preview}\n")
                f.write("\n")


def main():
    parser = argparse.ArgumentParser(
        description='Generate test cases from assignment markdown files using LLM'
    )
    parser.add_argument(
        'markdown_file',
        help='Path to the markdown file containing assignment description'
    )
    parser.add_argument(
        '--scope',
        required=True,
        help='Assignment scope (h0, h1, p1, etc.) - determines output directory'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    parser.add_argument(
        '--num-cases',
        type=int,
        default=5,
        help='Number of test cases to generate (default: 5)'
    )
    
    args = parser.parse_args()
    
    # Check if markdown file exists
    if not os.path.exists(args.markdown_file):
        print(f"Error: Markdown file not found: {args.markdown_file}", file=sys.stderr)
        sys.exit(1)
    
    # Read markdown content
    try:
        with open(args.markdown_file, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print(f"Error reading markdown file: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Determine output directory: <script_dir>/<scope>/tests/
    # This matches the directory structure expected by joj_sim.sh run command
    output_dir = script_dir / args.scope / "tests"
    
    print(f"Generating test cases from: {args.markdown_file}")
    print(f"Output directory: {output_dir}")
    print(f"Number of test cases: {args.num_cases}")
    
    # Generate test cases using LLM
    print("\n" + "="*60)
    print("Using LLM to generate test cases...")
    print("="*60)
    
    llm_generator = LLMTestCaseGenerator()
    test_cases = llm_generator.generate_test_cases(content, args.num_cases)
    
    if not test_cases:
        print("\n✗ LLM test case generation failed or returned no results.", file=sys.stderr)
        sys.exit(1)
    
    print(f"\n✓ Generated {len(test_cases)} test cases using LLM")
    
    # Save test cases
    tc_generator = TestCaseGenerator(output_dir)
    saved_count = tc_generator.save_test_cases(test_cases)
    
    print(f"\n{'='*60}")
    print(f"Saved {saved_count} test case(s) to {output_dir}")
    print(f"{'='*60}")
    
    # Print summary
    print("\nGenerated test cases:")
    for tc in test_cases:
        tc_edge = " [EDGE]" if tc.is_edge_case else ""
        print(f"  {tc.name}{tc_edge}: {tc.description}")
    
    print(f"\nTest files created:")
    print(f"  - {output_dir}/*.in (input files)")
    print(f"  - {output_dir}/*.out (expected output files)")
    print(f"  - {output_dir}/*.meta (metadata files)")
    print(f"  - {output_dir}/TEST_CASES_SUMMARY.txt (summary)")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
