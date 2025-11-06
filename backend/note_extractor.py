"""
Note extraction and summarization module.

This module handles the extraction of structured notes and action items
from transcribed text using BART model and rule-based extraction.
"""

import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

def extract_notes(transcript: str, models: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract structured notes from a transcript using a BART model.
    
    Args:
        transcript: The transcribed text to analyze
        models: Dictionary containing loaded models and configurations
        
    Returns:
        dict: Dictionary containing the summary and action items
    """
    try:
        # Check if we're in alternative mode (PyTorch not available, but using Google API)
        if models.get("alternative_mode", False):
            logger.info("Using rule-based note extraction (PyTorch not available)")
            # Use rule-based extraction for summary and action items
            summary = generate_rule_based_summary(transcript)
            action_items = extract_action_items(transcript)
            
            return {
                "summary": summary,
                "action_items": action_items
            }
        elif models.get("mock_mode", False):
            logger.warning("Running in demo mode - returning mock notes")
            return {
                "summary": "This is a demo summary. In the full version, this would be an AI-generated summary of your meeting transcript using BART model.",
                "action_items": [
                    {
                        "task": "Fix PyTorch installation to enable full functionality",
                        "assignee": "Developer",
                        "deadline": "ASAP"
                    },
                    {
                        "task": "Test the application with real audio files",
                        "assignee": "User",
                        "deadline": "After PyTorch fix"
                    }
                ]
            }
        
        # Get models and configurations
        model = models["summary_model"]
        tokenizer = models["summary_tokenizer"]
        device = models["device"]
        
        # Generate summary using BART
        inputs = tokenizer(
            f"summarize: {transcript}",
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        ).to(device)
        
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=150,
            min_length=50,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )
        
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        
        # Extract action items using rule-based approach
        action_items = extract_action_items(transcript)
        
        return {
            "summary": summary,
            "action_items": action_items
        }
        
    except Exception as e:
        logger.error(f"Error in note extraction: {str(e)}", exc_info=True)
        # Fallback to returning just the transcript if extraction fails
        return {
            "summary": f"Summary generation failed. Here's the full transcript:\n\n{transcript}",
            "action_items": []
        }

def generate_rule_based_summary(transcript: str) -> str:
    """
    Generate a summary using rule-based approach when AI models are not available.
    
    Args:
        transcript: The transcribed text to summarize
        
    Returns:
        str: A rule-based summary of the transcript
    """
    # Split into sentences
    sentences = [s.strip() for s in transcript.split('.') if s.strip()]
    
    # Take first few sentences as summary (simple approach)
    if len(sentences) <= 3:
        return transcript
    
    # Take first 2-3 sentences as summary
    summary_sentences = sentences[:min(3, len(sentences))]
    summary = '. '.join(summary_sentences) + '.'
    
    # Add a note about the method used
    return f"Summary (rule-based): {summary}\n\nNote: This summary was generated using rule-based extraction. For AI-powered summarization, PyTorch needs to be properly installed."

def extract_action_items(transcript: str) -> List[Dict[str, str]]:
    """
    Extract action items from transcript using rule-based approach.
    
    Args:
        transcript: The transcribed text to analyze
        
    Returns:
        list: List of action items with task, assignee, and deadline
    """
    action_items = []
    
    # Split into sentences and look for action indicators
    sentences = [s.strip() for s in transcript.split('.') if s.strip()]
    
    # Keywords that might indicate an action item
    action_keywords = [
        'need to', 'should', 'must', 'will', 'action item', 
        'todo', 'to do', 'assign', 'follow up', 'next steps'
    ]
    
    # Person indicators that might be assignees
    person_indicators = ['I', 'we', 'you', 'team', 'everyone']
    
    # Time indicators that might be deadlines
    time_indicators = ['today', 'tomorrow', 'next week', 'by', 'before', 'after']
    
    for sentence in sentences:
        # Check if sentence contains any action keywords
        if any(keyword in sentence.lower() for keyword in action_keywords):
            item = {
                'task': sentence.strip(),
                'assignee': 'Unassigned',
                'deadline': None
            }
            
            # Simple assignee detection
            for word in person_indicators:
                if word.lower() in sentence.lower():
                    item['assignee'] = word.capitalize()
                    break
            
            # Simple deadline detection
            for i, word in enumerate(sentence.lower().split()):
                if word in time_indicators:
                    # Get the next few words as context for the deadline
                    context = ' '.join(sentence.lower().split()[i:i+4])
                    item['deadline'] = context
                    break
            
            action_items.append(item)
    
    # Limit the number of action items to return
    return action_items[:5]
