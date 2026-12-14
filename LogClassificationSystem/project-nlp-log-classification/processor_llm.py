"""Groq LLM tier of the log-classification pipeline.

Sends a log message to a Groq-hosted model with a prompt that asks for one of
two categories wrapped in <category>...</category> tags, then parses that tag
back out of the reply. This tier exists for the free-text LegacyCRM logs that
the regex and BERT tiers cannot handle.

The Groq client is created at import time and reads GROQ_API_KEY from the
environment (load_dotenv() also picks it up from a .env file), so an API key is
required even for the standalone run of "python processor_llm.py".
"""
from dotenv import load_dotenv
from groq import Groq
import json
import re


load_dotenv()

groq = Groq()

def classify_with_llm(log_msg):
    """
    Generate a variant of the input sentence. For example,
    If input sentence is "User session timed out unexpectedly, user ID: 9250.",
    variant would be "Session timed out for user 9251"

    NOTE: the sentence above is stale text left over from the template this file
    was copied from and does not describe this function. classify_with_llm sends
    log_msg to Groq with a category prompt, extracts the text between the
    <category> tags from the reply, and returns it. Returns "Unclassified" when
    the reply contains no such tag.
    """
    # Ask for the label inside tags so that the reply can be parsed below.
    prompt = f'''Classify the log message into one of these categories: 
    (1) Workflow Error, (2) Deprecation Warning.
    If you can't figure out a category, use "Unclassified".
    Put the category inside <category> </category> tags. 
    Log message: {log_msg}'''

    chat_completion = groq.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        # model="llama-3.3-70b-versatile",
        model="deepseek-r1-distill-llama-70b",
        temperature=0.5
    )

    content = chat_completion.choices[0].message.content
    # DOTALL so a category that the model wraps onto two lines still matches;
    # a missing tag is tolerated.
    match = re.search(r'<category>(.*)<\/category>', content, flags=re.DOTALL)
    # Default for the case where the model replies without a usable tag.
    category = "Unclassified"
    if match:
        category = match.group(1)

    return category


if __name__ == "__main__":
    print(classify_with_llm(
        "Case escalation for ticket ID 7324 failed because the assigned support agent is no longer active."))
    print(classify_with_llm(
        "The 'ReportGenerator' module will be retired in version 4.0. Please migrate to the 'AdvancedAnalyticsSuite' by Dec 2025"))
    print(classify_with_llm("System reboot initiated by user 12345."))