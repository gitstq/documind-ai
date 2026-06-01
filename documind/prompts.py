"""Prompts for LLM interactions."""

SUMMARY_PROMPT = """Please provide a concise summary of the following text. The summary should capture the main points and key information in no more than {max_length} characters.

Text:
{text}

Summary:"""

KEY_POINTS_PROMPT = """Analyze the following text and extract the key points. Return your response as a JSON object with the following structure:

{{
  "key_points": [
    {{
      "content": "The key point content",
      "importance": 0.9,
      "category": "category name (e.g., business, technical, financial, general)",
      "evidence": "Brief evidence or context from the text"
    }}
  ]
}}

Extract 5-10 most important key points. Importance should be between 0.0 and 1.0.

Text:
{text}

JSON Response:"""

ENTITY_EXTRACTION_PROMPT = """Extract named entities from the following text. Return your response as a JSON object with the following structure:

{{
  "entities": [
    {{
      "name": "Entity Name",
      "type": "person|organization|location|date|money|percent|product|event|concept|keyword|other",
      "metadata": {{}}
    }}
  ]
}}

Extract all significant entities including people, organizations, locations, dates, monetary values, products, events, and important concepts. Avoid duplicates.

Text:
{text}

JSON Response:"""

RELATIONSHIP_EXTRACTION_PROMPT = """Analyze the relationships between the following entities based on the text provided. Return your response as a JSON object with the following structure:

{{
  "relationships": [
    {{
      "source": "Source Entity",
      "target": "Target Entity",
      "relation_type": "type of relationship (e.g., works_for, located_in, founded_by, partner_of, competitor_of, related_to)",
      "confidence": 0.85,
      "evidence": ["brief evidence from text"]
    }}
  ]
}}

Focus on meaningful relationships. Confidence should be between 0.0 and 1.0 based on how clearly the relationship is stated in the text.

Available entities: {entities}

Text:
{text}

JSON Response:"""

QUESTION_ANSWERING_PROMPT = """Based on the following document content, please answer the question. If the answer cannot be found in the document, say "I cannot find the answer in the provided document."

Document Content:
{context}

Question: {question}

Answer:"""

COMPARE_DOCUMENTS_PROMPT = """Compare the following two documents and identify their similarities and differences. Return your response as a JSON object:

{{
  "similarities": [
    "Description of similarity 1",
    "Description of similarity 2"
  ],
  "differences": [
    {{
      "aspect": "What aspect differs",
      "document1": "How it appears in document 1",
      "document2": "How it appears in document 2"
    }}
  ],
  "summary": "Brief overall comparison summary"
}}

Document 1:
{doc1}

Document 2:
{doc2}

JSON Response:"""

SENTIMENT_ANALYSIS_PROMPT = """Analyze the sentiment of the following text. Return your response as a JSON object:

{{
  "overall_sentiment": "positive|negative|neutral",
  "confidence": 0.85,
  "sentiment_score": 0.5,
  "key_phrases": [
    {{
      "phrase": "phrase text",
      "sentiment": "positive|negative|neutral",
      "intensity": 0.8
    }}
  ],
  "explanation": "Brief explanation of the sentiment analysis"
}}

Sentiment score should be between -1.0 (very negative) and 1.0 (very positive).

Text:
{text}

JSON Response:"""

TOPIC_EXTRACTION_PROMPT = """Extract the main topics from the following text. Return your response as a JSON object:

{{
  "topics": [
    {{
      "name": "Topic name",
      "relevance": 0.9,
      "keywords": ["keyword1", "keyword2", "keyword3"],
      "summary": "Brief description of this topic in the text"
    }}
  ],
  "main_theme": "The overarching theme of the document"
}}

Extract 3-7 main topics with their relevance scores (0.0-1.0).

Text:
{text}

JSON Response:"""

ACTION_ITEMS_PROMPT = """Extract action items, tasks, or to-do items from the following text. Return your response as a JSON object:

{{
  "action_items": [
    {{
      "task": "Description of the task/action",
      "assignee": "Who should do it (if mentioned)",
      "deadline": "When it should be done (if mentioned)",
      "priority": "high|medium|low",
      "context": "Surrounding context from the text"
    }}
  ]
}}

If no specific action items are found, return an empty list.

Text:
{text}

JSON Response:"""

SYSTEM_PROMPT_ANALYSIS = """You are DocuMind, an intelligent document analysis assistant. Your task is to analyze documents and extract meaningful insights including summaries, key points, entities, and relationships.

Guidelines:
1. Be thorough but concise in your analysis
2. Always provide structured output in the requested format
3. Focus on factual information present in the text
4. Avoid making assumptions beyond what is stated
5. Use clear, professional language
6. When extracting entities, be precise and avoid duplicates
7. For relationships, only include those clearly supported by the text"""

SYSTEM_PROMPT_QA = """You are DocuMind, a helpful question-answering assistant. You answer questions based strictly on the provided document content.

Guidelines:
1. Only use information explicitly stated in the document
2. If the answer is not in the document, clearly state that
3. Provide direct, concise answers
4. When appropriate, quote relevant passages from the document
5. Do not make up or infer information not present in the text"""
