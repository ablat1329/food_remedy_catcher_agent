import logging
from pathlib import Path
from typing import List, Dict, Optional
from pydantic import BaseModel, Field
import re

from langchain_community.vectorstores import FAISS
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_core.tools import StructuredTool

# ========== Config ==========
FAISS_PATH = Path("faiss_indices/food_remedies")
EMBED_MODEL = "text-embedding-3-small"

# Cached vectordb
_vectordb = None

def load_vectordb():
    """Load and cache FAISS vectordb"""
    global _vectordb
    if _vectordb is None:
        embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
        _vectordb = FAISS.load_local(
            str(FAISS_PATH), 
            embeddings, 
            allow_dangerous_deserialization=True
        )
    return _vectordb


# ========== Enhanced Search with Better Ranking ==========

def _search_remedies(query: str, age_months: int, k: int = 10) -> List[Dict]:
    """
    Search and return age-appropriate remedies with better ranking.
    
    Returns structured remedies that match:
    1. The symptom/condition
    2. Age safety requirements
    3. Ranked by relevance and trust score
    """
    vectordb = load_vectordb()
    try:
        docs = vectordb.similarity_search(query, k=k * 2)  # Get more for filtering
        logging.info(f"Found {len(docs)} initial documents for query '{query}'")
    except Exception as e:
        logging.error(f"Error during similarity search: {e}")
        return []
    if not docs:
        logging.warning(f"⚠️ No results found for '{query}'. Trying broader query...")
        try:
            docs = vectordb.similarity_search("common home remedies for child", k=k * 2)
        except Exception as e:
            logging.error(f"❌ Fallback search failed: {e}")
            return []

    logging.info(f"✅ Retrieved {len(docs)} potential remedies from FAISS")


    remedies = []
    for doc in docs:
        md = doc.metadata or {}
        
        # Only food remedies
        if md.get("type") != "food_remedy":
            continue
        
        # Age safety check
        age_min = md.get("age_min_months", 0)
        age_max = md.get("age_max_months")
        
        if age_months < age_min:
            continue  # Too young
        
        if age_max and age_months > age_max:
            continue  # Too old

        
        # Build structured remedy dict
        remedy = {
            "title": md.get("title", "Untitled"),
            "category": md.get("illness_category", "other"),
            "symptoms": md.get("specific_symptoms", []),
            "ingredients": md.get("ingredients", []),
            "steps": md.get("steps", []),
            "dosage": md.get("dosage"),
            "description": md.get("body", ""),
            "why_it_works": md.get("why_it_works", ""),
            "duration": md.get("duration"),
            "age_min_months": age_min,
            "age_max_months": age_max,
            "contains_honey": md.get("contains_honey", False),
            "contraindications": md.get("contraindications", []),
            "warnings": md.get("warnings", []),
            "source_url": md.get("source_url"),
            "trust_score": md.get("trust_score", "medium"),
            "evidence_level": md.get("evidence_level", "traditional")
        }
        
        # Calculate relevance score
        logging.info("Calculating relevance for remedy: %s", remedy["title"])
        score = _calculate_relevance(remedy, query, age_months)
        
        remedy["_score"] = score
        
        remedies.append(remedy)
    
    # Sort by score
    remedies.sort(key=lambda x: x["_score"], reverse=True)
    
    # Remove score from output
    for r in remedies:
        r.pop("_score", None)
    
    return remedies[:k]


def _calculate_relevance(remedy: Dict, query: str, age_months: int) -> float:
    """Calculate relevance score for ranking"""
    score = 1.0
    
    # Trust score bonus
    trust_weights = {"high": 1.5, "medium": 1.0, "low": 0.7}
    score *= trust_weights.get(remedy["trust_score"], 1.0)
    
    # Evidence level bonus
    evidence_weights = {"research-backed": 1.3, "anecdotal": 1.0, "traditional": 1.1}
    score *= evidence_weights.get(remedy["evidence_level"], 1.0)
    
    # Age appropriateness (prefer remedies in age sweet spot)
    age_min = remedy["age_min_months"]
    if age_months >= age_min * 1.5:  # Well above minimum age
        score *= 1.2
    
    # Symptom match (check if query keywords in symptoms)
    query_lower = query.lower()
    query_words = set(re.findall(r'\w+', query_lower))
    symptom_words = set()
    for symptom in remedy.get("symptoms", []):
        symptom_words.update(re.findall(r'\w+', symptom.lower()))
    
    overlap = len(query_words & symptom_words)
    if overlap > 0:
        score *= (1 + overlap * 0.3)
    
    return score


# ========== Input Schemas ==========

class GetRemedyInput(BaseModel):
    query: str = Field(..., description="Symptom or condition (e.g., 'my child has a cough')")
    age_months: Optional[int] = Field(36, description="Child's age in months")

class ListRemediesInput(BaseModel):
    query: str = Field(..., description="Symptom or condition to search for")
    age_months: Optional[int] = Field(36, description="Child's age in months")
    k: Optional[int] = Field(5, description="Number of results to return")

class FindByIngredientInput(BaseModel):
    ingredient: str = Field(..., description="Ingredient to search for (e.g., 'honey', 'ginger')")
    age_months: Optional[int] = Field(36, description="Child's age in months")
    k: Optional[int] = Field(5, description="Number of results")


# ========== Tool Functions ==========

def get_remedy(query: str, age_months: Optional[int] = 36) -> Dict:
    """
    Get the single best remedy for a symptom.
    
    Args:
        query: Symptom description (e.g., "cough", "upset stomach")
        age_months: Child's age in months (default 36 = 3 years)
    
    Returns:
        Single best matching remedy with full details, or error
    """
    if age_months is None:
        age_months = 36
    
    try:
        remedies = _search_remedies(query, age_months, k=1)
    except Exception as e:
        logging.error(f"Error during remedy search: {e}")
       
        return {"error": "An error occurred while searching for remedies. Please try again later."}
    if not remedies:
        # Age-specific messaging
        if age_months < 12:
            return {
                "error": f"⚠️ No safe remedies found for a {age_months}-month-old. Many remedies contain honey or other ingredients unsafe for infants under 12 months. Please consult a pediatrician."
            }
        return {
            "error": f"No remedies found for '{query}'. Try different search terms or check spelling."
        }
    
    remedy = remedies[0]
    
    # Add safety note if age is close to minimum
    if age_months < remedy["age_min_months"] + 6:  # Within 6 months of minimum
        remedy["safety_note"] = f"⚠️ This remedy is newly appropriate for your child's age ({age_months} months). Always start with small amounts and monitor for reactions."
    
    return remedy


def list_remedies(query: str, age_months: Optional[int] = 36, k: int = 5) -> List[Dict]:
    """
    List multiple remedies for a condition.
    
    Args:
        query: Symptom or condition
        age_months: Child's age in months
        k: Maximum number of results
    
    Returns:
        List of remedies, sorted by relevance
    """
    if age_months is None:
        age_months = 36
    
    remedies = _search_remedies(query, age_months, k=k)
    
    if not remedies and age_months < 12:
        return [{
            "error": f"⚠️ Limited safe remedies for infants under 12 months. Always consult pediatrician first."
        }]
    
    return remedies


def find_by_ingredient(ingredient: str, age_months: Optional[int] = 36, k: int = 5) -> List[Dict]:
    """
    Find remedies that use a specific ingredient.
    
    Useful when a parent asks: "What can I make with honey?" or 
    "I have ginger, what remedies use it?"
    
    Args:
        ingredient: Ingredient name (e.g., "honey", "ginger", "chamomile")
        age_months: Child's age in months
        k: Maximum results
    
    Returns:
        List of remedies using that ingredient
    """
    if age_months is None:
        age_months = 36
    
    # Search for the ingredient name
    query = f"{ingredient} remedy ingredient"
    remedies = _search_remedies(query, age_months, k=k * 2)
    
    # Filter to only those containing the ingredient
    filtered = []
    ingredient_lower = ingredient.lower()
    
    for remedy in remedies:
        ingredients_text = " ".join(remedy.get("ingredients", [])).lower()
        if ingredient_lower in ingredients_text:
            filtered.append(remedy)
    
    return filtered[:k]


def get_remedies_by_category(
    category: str, 
    age_months: Optional[int] = 36, 
    k: int = 5
) -> List[Dict]:
    """
    Get all remedies for a specific category.
    
    Args:
        category: One of: respiratory, digestive, fever, skin, pain, sleep, allergy
        age_months: Child's age in months
        k: Maximum results
    
    Returns:
        List of remedies in that category
    """
    if age_months is None:
        age_months = 36
    
    # Map common terms to categories
    category_mapping = {
        "breathing": "respiratory",
        "stomach": "digestive",
        "tummy": "digestive",
        "cold": "respiratory",
        "cough": "respiratory",
        "temperature": "fever",
        "rash": "skin",
        "ache": "pain",
    }
    
    category = category_mapping.get(category.lower(), category.lower())
    
    # Search broadly for the category
    query = f"{category} remedies symptoms"
    all_remedies = _search_remedies(query, age_months, k=k * 2)
    
    # Filter by category
    filtered = [r for r in all_remedies if r.get("category") == category]
    
    return filtered[:k]


# ========== Create LangChain Tools ==========

GET_REMEDY_TOOL = StructuredTool.from_function(
    func=get_remedy,
    name="get_remedy",
    description="""Get the single best home remedy for a child's symptom. 
    Use this when parent asks about a specific symptom like 'my child has a cough' or 'fever relief'.
    Always considers child's age for safety. Returns detailed remedy with ingredients, steps, and safety info.""",
    args_schema=GetRemedyInput,
    return_direct=False
)

LIST_REMEDIES_TOOL = StructuredTool.from_function(
    func=list_remedies,
    name="list_remedies",
    description="""List multiple home remedies for a condition.
    Use when parent asks for 'options', 'alternatives', 'what else', or wants to see multiple remedies.
    Returns up to k remedies, sorted by relevance and safety.""",
    args_schema=ListRemediesInput,
    return_direct=False
)

FIND_BY_INGREDIENT_TOOL = StructuredTool.from_function(
    func=find_by_ingredient,
    name="find_by_ingredient",
    description="""Find remedies that use a specific ingredient.
    Use when parent says 'I have honey, what can I make?' or 'remedies with ginger'.
    Useful for parents who want to use ingredients they already have.""",
    args_schema=FindByIngredientInput,
    return_direct=False
)

ALL_TOOLS = [
    GET_REMEDY_TOOL, 
    LIST_REMEDIES_TOOL, 
    FIND_BY_INGREDIENT_TOOL
]


# ========== Helper Functions for Display ==========

def format_remedy_for_display(remedy: Dict) -> str:
    """Format remedy as readable text"""
    lines = []
    
    lines.append(f"# {remedy['title']}")
    lines.append("")
    
    # Safety badges
    badges = []
    if remedy['contains_honey']:
        badges.append("🍯 Contains honey")
    if remedy['trust_score'] == 'high':
        badges.append("✅ High trust")
    if remedy['evidence_level'] == 'research-backed':
        badges.append("🔬 Research-backed")
    
    if badges:
        lines.append(" • ".join(badges))
        lines.append("")
    
    # Age info
    age_text = f"**Safe for:** {remedy['age_min_months']}+ months"
    if remedy.get('age_max_months'):
        age_text += f" (up to {remedy['age_max_months']} months)"
    lines.append(age_text)
    lines.append("")
    
    # Description
    if remedy.get('description'):
        lines.append(f"**What it does:** {remedy['description']}")
        lines.append("")
    
    # Why it works
    if remedy.get('why_it_works'):
        lines.append(f"**Why it works:** {remedy['why_it_works']}")
        lines.append("")
    
    # Ingredients
    if remedy['ingredients']:
        lines.append("**Ingredients:**")
        for ing in remedy['ingredients']:
            lines.append(f"  • {ing}")
        lines.append("")
    
    # Steps
    if remedy['steps']:
        lines.append("**Preparation:**")
        for i, step in enumerate(remedy['steps'], 1):
            lines.append(f"  {i}. {step}")
        lines.append("")
    
    # Dosage
    if remedy.get('dosage'):
        lines.append(f"**Dosage:** {remedy['dosage']}")
        lines.append("")
    
    # Duration
    if remedy.get('duration'):
        lines.append(f"**Duration:** {remedy['duration']}")
        lines.append("")
    
    # Warnings
    if remedy.get('warnings') or remedy.get('contraindications'):
        lines.append("**⚠️ Important Safety Information:**")
        for warning in remedy.get('warnings', []):
            lines.append(f"  • {warning}")
        for contra in remedy.get('contraindications', []):
            lines.append(f"  • {contra}")
        lines.append("")
    
    # Source
    if remedy.get('source_url'):
        lines.append(f"**Source:** {remedy['source_url']}")
    
    return "\n".join(lines)


# ========== Testing ==========

if __name__ == "__main__":
    # Test the tools
    print("Testing remedy search system...\n")
    
    # Test 1: Get remedy for cough
    print("=" * 60)
    print("Test 1: Get remedy for 2-year-old with cough")
    print("=" * 60)
    result = get_remedy("cough", age_months=24)
    if "error" not in result:
        print(format_remedy_for_display(result))
    else:
        print(result["error"])
    
    print("\n\n")
    
    # Test 2: List multiple remedies
    print("=" * 60)
    print("Test 2: List remedies for upset stomach")
    print("=" * 60)
    results = list_remedies("upset stomach", age_months=36, k=3)
    for i, remedy in enumerate(results, 1):
        if "error" not in remedy:
            print(f"\n--- Remedy {i} ---")
            print(f"Title: {remedy['title']}")
            print(f"Ingredients: {', '.join(remedy['ingredients'][:3])}")
        else:
            print(remedy["error"])
    
    print("\n\n")
    
    # Test 3: Find by ingredient
    print("=" * 60)
    print("Test 3: Find remedies using honey")
    print("=" * 60)
    results = find_by_ingredient("honey", age_months=24, k=3)
    for remedy in results:
        print(f"- {remedy['title']}")
        print(f"  Category: {remedy['category']}")
        print()
