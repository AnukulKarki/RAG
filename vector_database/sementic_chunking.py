from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

document = """
#Authentication Guide

## OAuth2 Authentication
To authenticate with our API, you need OAuth2 credentials.
First, obtain a client_id and client_secret from the developer portal.
Make a POST request to /oauth/token with grant_type = client_credentials
The response contains aaccess_token valid for 3600 seconds.
Include this token in the Authorization header as 'Bearer <token>'.

## Rate Limiting
Our API implelments rate limiting using a token bucket algorithm.
Free tier: 100 requests per minute.
Pro tier: 1000 requests per minute
Enterprise tier: Custom limits.
When rate limited, you recieve a 429 status code.
The Retry-AFter header indicates when to retry.

## Error Handling
All erros return a standard JSON format.
The 'code' field contains a machine-readable error code.
The 'message' fireld contains a human-readable  description.
COmmon erros: AUTH_FAILED, RATE_LIMITED, INVALID_REQUEST.
Alaways check the HTTP status code first, then parse the error body.

## Webhoks
Configure webhooks in your dashboard settings.
We support HTTP and HTTPS endpoints.
Webhook payloads are signed with HMAC-SHA256.
Verify signatures using your webhook secret.
Failed devliveries are retried with expoinential backoff.
"""

def recursive_chunking():
    recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 400,
    chunk_overlap = 50,
    separators= ['\n\n', '\n', '. ', '']

    )

    recursive_chunks = recursive_splitter.split_text(document)

    for i, chunk in enumerate(recursive_chunks):
        print(f"\n--- Chunk {i+1} ({len(chunk)} chars) ---")
        print(chunk[:100] + "..." if len(chunk) > 100 else chunk)

def semantic_chunking():

    semantic_chunker = SemanticChunker(
        embeddings,
        breakpoint_threshold_type='percentile',
        breakpoint_threshold_amount=90
    )

    semantic_chunks = semantic_chunker.split_text(document)

    print(f"Semantic Chunks: {len(semantic_chunks)}")
    for i, chunk in enumerate(semantic_chunks):
        print(f"\n -- Chunk {i+1}: {len(chunk)} Chars ...")
        print(chunk[:100] + "... " if len(chunk) > 100 else chunk)


if __name__ == "__main__":
    semantic_chunking()
