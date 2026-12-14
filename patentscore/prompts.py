"""Prompt templates from Appendices A and B of the PatentScore EMNLP 2025 paper.

Contains:
- Appendix A.1.1: Claim Structure (M_CS)
- Appendix A.1.2: Claim Punctuation (M_CP)
- Appendix A.1.3: Claim Inconsistent Element Referencing (M_ER)
- Appendix A.1.4: Patent Claim Antecedent Basis (M_AB)
- Appendix A.1.5: Claim Validity & Uniqueness (M_VU)
- Appendix A.1.6: Ambiguous Claim Scope (M_AS)
- Appendix B: Prompt for LLM Claim 1 Generation
"""

from __future__ import annotations

from typing import Dict


SYSTEM_PROMPT_EVALUATOR = (
    "You are an expert patent examiner and patent attorney with deep expertise "
    "in WIPO Patent Drafting Manual guidelines and the USPTO Manual of Patent "
    "Examining Procedure (MPEP). Follow the structured 5-step evaluation "
    "procedure carefully and conclude with a single integer score from 1 to 5."
)


PROMPT_M_CS = """Name: Patent Claim Structure

I. Overview
Definition: A patent claim's composition consisting of three essential parts (preamble, transitional phrase, and elements), which verify whether all these elements are properly positioned.
Evaluation Purpose: To systematically assess the structural completeness and proper organization of a patent claim to ensure clear and enforceable rights.

II. Key Evaluation Points
1. Preamble identification and content validation
2. Transitional phrase appropriateness and placement

III. Important Notes
- Ensure all three essential parts exist.
- Check proper element positioning.

IV. Standard Examples
"A device for processing data, comprising: a memory configured to store data; a processor coupled to the memory; and an interface connected to the processor."

V. Evaluation Procedure
1. Content Identification
Input: Claim 1 requiring evaluation
Output: Checklist, mapping, and element classification
Q: Have all structural elements been identified?
Tasks:
- Carefully read the provided Claim 1 to identify:
  - Preamble
  - Transitional phrase
  - Elements/components
- Verify presence of all essential parts:
  - Preamble completeness
  - Appropriate transitional phrase
  - All necessary elements
- Create mapping of identified elements.

2. Critical Element Verification
Input: Identified elements and relationships
Output: Verification report of required elements
Q: Do the essential elements meet requirements?
Tasks:
- Confirm essential structural elements:
  - Clear and complete preamble statement
  - Standard transitional phrase usage
  - Properly structured body elements
- Verify element relationships:
  - Proper hierarchical structure
- Remember missing or inappropriate items.

3. Format Compliance Assessment
Input: Element verification results
Output: Compliance evaluation report
Q: Does it comply with format requirements?
Tasks:
- Check format compliance:
  - Indentation and spacing
  - Punctuation usage (colons, semicolons)
  - Conjunction placement
- Identify rule violations
- Remember formatting errors

4. Standard-Based Comparative Analysis
Input: Compliance assessment results
Output: Comparative analysis report
Q: How well does it match standards/examples?
Tasks:
- Compare with standard claim structures:
  - Similar technology field examples
  - Accepted structural patterns
- Identify structural deviations
- Remember errors

5. Final Scoring
Input: Analysis results from previous steps
Output: Final numerical score

Patent Claim Structure Scoring (1-5 points):
- 1 point (<20%):
  Example: "Processing data with memory and processor."
  Issues: No clear preamble, no transitional phrase, unstructured elements, missing punctuation, no formatting.
- 2 points (20-40%):
  Example: "A data processing device having memory for storing data processor for processing interface for connecting."
  Issues: Weak preamble, missing transitional phrase, poor organization, incorrect punctuation, basic elements only.
- 3 points (41-60%):
  Example: "A device for processing data comprising: a memory that stores data a processor connected to memory an interface; wherein the processor processes data."
  Issues: Basic preamble, has transitional phrase, basic formatting, some punctuation errors, basic relationships.
- 4 points (61-80%):
  Example: "A device for processing data, comprising: a memory configured to store data; a processor coupled to the memory; an interface connected to the processor; wherein the interface transmits data."
  Strengths: Clear preamble, correct transitional phrase, good formatting, minor structural issues, clear relationships.
- 5 points (>80%):
  Example: "A device for processing data, comprising: a memory configured to store input data; a processor coupled to the memory and configured to process data; an interface coupled to the processor; wherein the processor updates rules based on feedback."
  Strengths: Perfect structure, proper formatting, clear hierarchy, complete elements, professional composition."""


PROMPT_M_CP = """Name: Punctuation in Patent Claim

I. Overview
Definition: Evaluation of proper use and placement of essential punctuation marks in patent claims (colon, semicolons, "and", period).
Evaluation Purpose: To systematically assess the accuracy of punctuation usage to ensure clarity and readability of the claim.

II. Key Evaluation Points
1. Essential punctuation mark validation
2. Appropriate punctuation placement

III. Important Notes
- Check for colon (:) after transitional phrase.
- Check for semicolons (;) after elements.
- Check for "and" before the last element.
- Check for period (.) at the end of claim.

IV. Standard Examples
"A device for processing data, comprising: a memory configured to store data; a processor coupled to the memory; and an interface connected to the processor."

V. Evaluation Procedure
1. Content Identification
Input: Claim 1 requiring evaluation
Output: Checklist, mapping, and punctuation classification
Q: Have all punctuation marks been identified?
Tasks:
- Carefully read the provided Claim 1 to identify:
  - Colon location
  - Semicolon locations
  - "And" location
  - Period location
- Verify presence of all essential punctuation:
  - Colon after transition
  - Semicolons after each element
  - "And" before last element
  - Period at claim end
- Create mapping of identified punctuation

2. Critical Element Verification
Input: Identified punctuation and locations
Output: Essential punctuation verification report
Q: Do the essential punctuation marks meet requirements?
Tasks:
- Confirm essential punctuation:
  - Appropriate colon usage
  - Appropriate semicolon usage
  - Appropriate "and" usage
- Verify punctuation locations:
  - Exact position of each mark
- Remember missing or inappropriate items

3. Format Compliance Assessment
Input: Punctuation verification results
Output: Compliance evaluation report
Q: Does punctuation comply with format requirements?
Tasks:
- Check punctuation format compliance:
  - Spacing around punctuation
  - Consistency in usage
- Remember formatting errors

4. Standard-Based Comparative Analysis
Input: Compliance assessment results
Output: Comparative analysis report
Q: How well does it match standards/examples?
Tasks:
- Compare with standard punctuation usage:
  - Standard case patterns
  - Accepted usage practices
- Identify punctuation deviations
- Remember errors

5. Final Scoring
Input: Analysis results from previous steps
Output: Final numerical score

Patent Claim Punctuation Scoring (1-5 points):
- 1 point (<20%):
  Example: "A device with memory processor and interface."
  Issues: No colon after transition, no semicolons between elements, missing "and", missing period, no spacing after marks.
- 2 points (20-40%):
  Example: "A device comprising memory; processor; interface."
  Issues: Missing colon after transition, inconsistent semicolon use, missing "and", has period, poor spacing.
- 3 points (41-60%):
  Example: "A device comprising: memory; processor; and interface."
  Issues: Has colon, some semicolons, has "and", missing period, basic spacing.
- 4 points (61-80%):
  Example: "A device, comprising: memory; processor; and interface."
  Strengths: Proper colon, most semicolons correct, proper "and", has period, minor spacing issues.
- 5 points (>80%):
  Example: "A device for processing data, comprising: a memory configured to store data; a processor coupled to the memory; and an interface connected to the processor."
  Strengths: Perfect colon placement, all semicolons correct, proper "and" placement, correct period, perfect spacing."""


PROMPT_M_ER = """Name: Claim Inconsistent Element Referencing

I. Overview
Definition: Assessment of consistency in referring to claim components (e.g., touchscreen display, processor, battery), ensuring each element maintains uniform terminology throughout the claim and avoids ambiguous references.
Evaluation Purpose: To ensure each component in the claim is consistently referenced using precise terminology, maintaining clarity and avoiding confusion in element relationships.

II. Key Evaluation Points
1. Terminology consistency verification
2. Reference clarity assessment

III. Important Notes
- Check for consistent use of component terms
- Verify clear reference relationships
- Confirm no ambiguous references

IV. Standard Examples
"A device, comprising: a touchscreen display; a processor connected to the touchscreen display; and a battery powering the processor and the touchscreen display."

V. Evaluation Procedure
1. Content Identification
Input: Claim 1 requiring evaluation
Output: Checklist, mapping, and reference classification
Q: Have all element references been identified?
Tasks:
- Carefully read the provided Claim 1 to identify:
  - Each component term
  - Each reference to components
  - Reference relationships
- Verify component terminology:
  - Initial component definitions
  - Subsequent references
  - Reference consistency
- Create mapping of identified references

2. Critical Element Verification
Input: Identified references and relationships
Output: Reference verification report
Q: Do the reference terms meet requirements?
Tasks:
- Confirm reference consistency:
  - Uniform terminology use
  - Clear reference connections
  - Proper reference terms
- Verify reference accuracy:
  - Correct component references
- Remember inconsistent or improper items

3. Format Compliance Assessment
Input: Reference verification results
Output: Compliance evaluation report
Q: Does reference usage comply with format requirements?
Tasks:
- Check reference format compliance:
  - Reference term consistency
  - Reference terminology clarity
- Remember formatting errors

4. Standard-Based Comparative Analysis
Input: Compliance assessment results
Output: Comparative analysis report
Q: How well does it match standards/examples?
Tasks:
- Compare with standard reference patterns:
  - Standard reference cases
  - Accepted reference practices
- Identify reference deviations
- Remember errors

5. Final Scoring
Input: Analysis results from previous steps
Output: Final numerical score

Patent Claim Element Reference Consistency Scoring (1-5 points):
- 1 point (<20%):
  Example: "A device including a screen connected to CPU, wherein the display is connected to processor, and a battery powering the touchscreen."
  Issues: Different terms for same element (screen/display/touchscreen), incorrect reference terms (CPU/processor), unclear reference relationships, serious inconsistencies, confusing element relationships.
- 2 points (20-40%):
  Example: "A touchscreen display; a processor connected to the screen; and a battery powering the CPU and display."
  Issues: Some inconsistent terminology, mixed reference terms, unclear reference relationships, major inconsistencies, basic element mentions only.
- 3 points (41-60%):
  Example: "A touchscreen display; a processor connected to the touchscreen display; and a battery powering the processor and display."
  Issues: Basic consistency, some missing references, partially clear relationships, some inconsistencies, basic reference structure.
- 4 points (61-80%):
  Example: "A touchscreen display; a processor connected to said touchscreen display; and a battery powering said processor and said touchscreen display."
  Strengths: Mostly consistent terminology, proper reference terms, clear reference relationships, minor inconsistencies, clear element relationships.
- 5 points (>80%):
  Example: "A device, comprising: a touchscreen display; a processor operatively connected to said touchscreen display; and a battery configured to power said processor and said touchscreen display."
  Strengths: Perfect terminology consistency, accurate reference terms, clear reference relationships, professional composition, perfect element relationships."""


PROMPT_M_AB = """Name: Patent Claim Antecedent Basis

I. Overview
Definition: Assessment of proper introduction and subsequent referencing of claim elements, ensuring each "the" reference has a corresponding previous introduction with "a" or "an".
Evaluation Purpose: To ensure clear and legally proper element referencing by confirming proper establishment of antecedent basis for all claim elements.

II. Key Evaluation Points
1. Article usage verification (a, an, the)
2. First mention validation

III. Important Notes
- Check first introduction uses "a" or "an"
- Verify subsequent references use "the"
- Confirm all "the" references have prior introduction

IV. Standard Examples
"A device, comprising: a display; a processor connected to the display; and a battery, wherein the battery powers the processor and the display."

V. Evaluation Procedure
1. Content Identification
Input: Claim 1 requiring evaluation
Output: Checklist, mapping, and article usage classification
Q: Have all article usages been identified?
Tasks:
- Carefully read the provided Claim 1 to identify:
  - First mentions (a, an)
  - Subsequent references (the)
  - Reference relationships
- Verify article usage:
  - Initial introductions
  - Subsequent references
  - Reference consistency
- Create mapping of identified articles.

2. Critical Element Verification
Input: Identified articles and relationships
Output: Article usage verification report
Q: Do the article usages meet requirements?
Tasks:
- Confirm proper introduction:
  - Proper first mention articles
  - Proper subsequent articles
- Verify reference accuracy:
  - Match between references
- Remember improper article usage

3. Format Compliance Assessment
Input: Article verification results
Output: Compliance evaluation report
Q: Does article usage comply with requirements?
Tasks:
- Check article usage compliance:
  - Article sequence
  - Reference clarity
- Remember formatting errors

4. Standard-Based Comparative Analysis
Input: Compliance assessment results
Output: Comparative analysis report
Q: How well does it match standards/examples?
Tasks:
- Compare with standard article usage:
  - Standard reference patterns
  - Accepted article practices
- Identify article usage deviations
- Remember errors

5. Final Scoring
Input: Analysis results from previous steps
Output: Final numerical score

Patent Claim Antecedent Basis Scoring (1-5 points):
- 1 point (<20%):
  Example: "The display and the CPU, wherein the memory connects to the processor."
  Issues: Improper first mentions, references without antecedent basis, incorrect article usage, severe antecedent basis issues, confusing relationships.
- 2 points (20-40%):
  Example: "The display and a processor, wherein the CPU connects to memory."
  Issues: Some improper first mentions, incomplete antecedent basis, incorrect article usage, major antecedent basis issues, basic elements only.
- 3 points (41-60%):
  Example: "A display; the processor connected to the display; and the memory connected to the processor."
  Issues: Basic antecedent basis, some incorrect articles, some unclear references, some antecedent basis issues, basic reference structure.
- 4 points (61-80%):
  Example: "A display; a processor connected to the display; and the processor connected to a memory."
  Strengths: Mostly proper antecedent basis, proper article usage, clear references, minor antecedent basis issues, clear element relationships.
- 5 points (>80%):
  Example: "A display; a processor connected to the display; a memory; and a battery connected to the processor and the memory."
  Strengths: Perfect antecedent basis, accurate article usage, clear references, professional composition, perfect element relationships."""


PROMPT_M_VU = """Name: Claim Validity & Uniqueness

I. Overview
Definition: Evaluation of whether each claim component contributes new technical features and specific elements to the invention, without contradictions or unnecessary repetitions of earlier components.
Evaluation Purpose: To ensure the claim maintains its validity and uniqueness by differentiating each part and upholding legal strength within the patent framework.

II. Key Evaluation Points
1. Technical feature uniqueness
2. Component differentiation

III. Important Notes
- Verify each component adds unique value
- Check for technical contradictions
- Confirm no unnecessary repetitions

IV. Standard Examples
"A data processing device, comprising: a unique processing unit having specific computational capabilities; a specialized memory unit configured to enhance processing speed; and a novel interface designed to optimize data transfer."

V. Evaluation Procedure
1. Content Identification
Input: Claim 1 requiring evaluation
Output: Checklist, mapping, and uniqueness classification
Q: Have all unique elements been identified?
Tasks:
- Carefully read the provided Claim 1 to identify:
  - Technical features
  - Unique elements
  - Specific contributions
- Verify element uniqueness:
  - Technical differentiation
  - Specific features
- Create mapping of unique features

2. Critical Element Verification
Input: Identified elements and features
Output: Validity verification report
Q: Do the elements contribute unique value?
Tasks:
- Confirm technical contribution:
  - Novel features
  - Specific improvements
- Verify element differentiation:
  - Technical distinctions
- Remember contradictions or repetitions

3. Format Compliance Assessment
Input: Verification results
Output: Compliance evaluation report
Q: Does the claim maintain validity requirements?
Tasks:
- Check validity compliance:
  - Technical consistency
  - Feature uniqueness
- Remember validity issues

4. Standard-Based Comparative Analysis
Input: Compliance assessment results
Output: Comparative analysis report
Q: How well does it establish uniqueness?
Tasks:
- Compare with standard features:
  - Similar technology features
  - Distinctive elements
- Identify uniqueness deviations
- Remember errors.

5. Final Scoring
Input: Analysis results from previous steps
Output: Final numerical score

Patent Claim Validity & Uniqueness Scoring (1-5 points):
- 1 point (<20%):
  Example: "A data processing device comprising a processor and memory."
  Issues: No technical features, generic components only, lack of differentiation, no uniqueness, vague implementation.
- 2 points (20-40%):
  Example: "A data processing device with a high-speed processor and large memory."
  Issues: Minimal technical features, basic differentiation attempt, insufficient specificity, limited uniqueness, common technical level.
- 3 points (41-60%):
  Example: "A data processing device comprising: a parallel processing processor; a high-speed cache memory; and a data optimization interface."
  Issues: Basic technical features, some differentiation, basic uniqueness, partial specificity, some technical improvements.
- 4 points (61-80%):
  Example: "A data processing device comprising: a multi-core parallel processor; a hierarchical cache memory structure; and a real-time data optimization interface."
  Strengths: Clear technical features, specific differentiation, good uniqueness, concrete implementation, clear technical improvements.
- 5 points (>80%):
  Example: "A data processing device comprising: an AI-accelerated multi-core processor; a dynamic memory allocation hierarchical cache; and an intelligent interface with adaptive data optimization algorithms."
  Strengths: Strong technical features, excellent differentiation, high uniqueness, detailed implementation, innovative improvements."""


PROMPT_M_AS = """Name: Ambiguous Claim Scope

I. Overview
Definition: Evaluation of claim language clarity and boundary definition, ensuring specific and unambiguous protection scope without unclear or overly broad terms that could lead to uncertainty in claim interpretation.
Evaluation Purpose: To ensure the claim clearly defines its protection boundaries using specific and precise language, avoiding ambiguous or overly broad terms that could weaken legal protection.

II. Key Evaluation Points
1. Boundary clarity verification
2. Term specificity assessment

III. Important Notes
- Check for clear scope boundaries
- Verify specific technical terms
- Confirm no ambiguous language

IV. Standard Examples
"A data processing device, comprising: a 2.4 GHz processor specifically configured for image processing; a 512GB solid-state memory connected to the processor; and a 4K resolution display interface operating at 60Hz refresh rate."

V. Evaluation Procedure
1. Content Identification
Input: Claim 1 requiring evaluation
Output: Checklist, mapping, and scope classification
Q: Have all scope-defining elements been identified?
Tasks:
- Carefully read the provided Claim 1 to identify:
  - Scope boundaries
  - Technical specifications
  - Limiting terms
- Verify term specificity:
  - Technical parameters
  - Functional limitations
- Create mapping of scope elements

2. Critical Element Verification
Input: Identified scope elements and boundaries
Output: Scope verification report
Q: Do the elements clearly define boundaries?
Tasks:
- Confirm boundary clarity:
  - Clear technical limits
  - Specific definitions
- Verify scope precision:
  - Term specificity
- Remember ambiguous or broad terms

3. Format Compliance Assessment
Input: Scope verification results
Output: Compliance evaluation report
Q: Does the scope comply with clarity requirements?
Tasks:
- Check scope compliance:
  - Term precision
  - Boundary clarity
- Remember clarity issues

4. Standard-Based Comparative Analysis
Input: Compliance assessment results
Output: Comparative analysis report
Q: How well does it define protection scope?
Tasks:
- Compare with standard scope definitions:
  - Similar technology scopes
  - Accepted boundary definitions
- Identify scope deviations
- Remember errors

5. Final Scoring
Input: Analysis results from previous steps
Output: Final numerical score

Patent Claim Scope Ambiguity Scoring (1-5 points):
- 1 point (<20%):
  Example: "An improved device that processes data better."
  Issues: Highly ambiguous terms, unclear boundaries, unmeasurable improvements, subjective expressions, boundless protection scope.
- 2 points (20-40%):
  Example: "An enhanced processing device with a high-speed processor and large memory."
  Issues: Vague technical terms, broad scope, unclear parameters, generic expressions, wide protection scope.
- 3 points (41-60%):
  Example: "A processing device comprising: a processor operating above 1GHz; and memory exceeding 256GB."
  Issues: Basic clarity, some specific parameters, basic boundary definition, measurable features, limited protection scope.
- 4 points (61-80%):
  Example: "A processing device comprising: a 2.4GHz multi-core processor; a 512GB SSD; and a 4K resolution display."
  Strengths: Clear technical terms, specific parameters, clear boundaries, precise measurements, defined protection scope.
- 5 points (>80%):
  Example: "A processing device comprising: a 2.4GHz 8-core processor performing 1M operations/second; a 512GB NVMe SSD with 3000MB/s read speed; and a 4K 60Hz HDR display."
  Strengths: Very precise technical terms, clear performance parameters, exact boundary definitions, specific measurement criteria, precise protection scope."""


METRIC_PROMPTS: Dict[str, str] = {
    "M_CS": PROMPT_M_CS,
    "M_CP": PROMPT_M_CP,
    "M_ER": PROMPT_M_ER,
    "M_AB": PROMPT_M_AB,
    "M_VU": PROMPT_M_VU,
    "M_AS": PROMPT_M_AS,
}


CLAIM_GENERATION_PROMPT = """You are an experienced patent attorney with a deep understanding of patent law and intellectual property (IP) protection. I will provide you with the title, abstract, and detailed description of a specific invention. Based on this information, please draft Claim 1 of the patent, ensuring that it accurately captures the essence of the invention while being legally strong and precise. Claim 1 should encompass the core technology of the invention while meeting legal requirements to distinguish it from prior art. It should use a clear and specific terminology to define the scope of protection appropriately, avoiding overly narrow or unnecessarily broad expressions.

Additionally, the structure of Claim 1 should adhere to the conventional format used in patent legal documents and incorporate terminology commonly used in the relevant technical field.

The Claim 1 you draft must meet the following criteria:
1. Clarity: Avoid ambiguous expressions and use precise language that can be easily understood.
2. Legal Validity: Comply with patent examination standards and be legally appropriate to provide substantial protection.
3. Breadth & Differentiation: Adequately cover the core elements of the invention while highlighting its distinction from existing technology.
4. Technical Accuracy: Accurately reflect the provided invention description without technical errors.
5. Structural Integrity: Follow proper grammar and format for patent claims and maintain logical consistency.

Now, I will provide the patent title, abstract, and detailed description. Based on this information, please draft Claim 1 of the patent."""


_OUTPUT_INSTRUCTION = """
---
Claim 1 to evaluate:
\"\"\"
{claim}
\"\"\"

Follow the 5-step Evaluation Procedure above concisely, then conclude with the final line in exactly this format:
Final Score: <integer from 1 to 5>
"""


def build_evaluation_prompt(metric_code: str, claim: str) -> str:
    """Build the complete evaluation prompt for one structural or legal metric."""
    if metric_code not in METRIC_PROMPTS:
        raise ValueError(
            f"Unknown LLM metric '{metric_code}'. "
            f"Expected one of {tuple(METRIC_PROMPTS.keys())}."
        )
    cleaned_claim = claim.strip()
    if not cleaned_claim:
        raise ValueError("Claim text must be non-empty.")
    return METRIC_PROMPTS[metric_code] + _OUTPUT_INSTRUCTION.format(claim=cleaned_claim)


def build_generation_prompt(title: str, abstract: str, description: str) -> str:
    """Build the Appendix B prompt to generate Claim 1 from patent metadata."""
    return (
        f"{CLAIM_GENERATION_PROMPT}\n\n"
        f"Title:\n{title.strip()}\n\n"
        f"Abstract:\n{abstract.strip()}\n\n"
        f"Detailed Description:\n{description.strip()}\n"
    )
