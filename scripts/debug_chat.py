#!/usr/bin/env python3
"""Debug chat endpoint errors"""

import traceback
import sys
import os

# Change to backend directory
os.chdir('backend')
sys.path.insert(0, '.')

from agents.supervisor import SupervisorAgent
import requests

# First seed and investigate
BASE_URL = 'http://localhost:8000/api/v1'
print("Seeding demo cases...")
requests.post(f'{BASE_URL}/demo/seed')
print("Running investigation...")
requests.post(f'{BASE_URL}/cases/REC-2001/investigate')

# Now test chat with error handling
supervisor = SupervisorAgent()

print("\n" + "="*60)
print("Testing _ai_answer method...")
print("="*60)
try:
    answer, tools, evidence_ids = supervisor._ai_answer('REC-2001', 'What is the status?')
    if answer:
        print(f"✓ AI Answer: {answer[:200]}")
        print(f"✓ Tools: {tools}")
        print(f"✓ Evidence: {evidence_ids}")
    else:
        print("✗ AI answer returned None (probably using fallback)")
except Exception as e:
    print(f"✗ Error in _ai_answer: {e}")
    traceback.print_exc()

print("\n" + "="*60)
print("Testing full chat method...")
print("="*60)
try:
    result = supervisor.chat('REC-2001', 'What is the status?')
    print(f"✓ Chat successful")
    print(f"✓ Response: {result.message.content[:200]}")
    print(f"✓ Tools used: {result.message.tools_used}")
except Exception as e:
    print(f"✗ Error in chat: {e}")
    traceback.print_exc()
